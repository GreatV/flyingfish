use crate::backend::SpecBudget;
#[cfg(feature = "cuda")]
use crate::backend::setup::CacheKey;
use crate::backend::setup::LinearShape;
use crate::model_spec::config::Config;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeSet, hash_map::DefaultHasher},
    fs,
    hash::Hasher,
    io::Write,
    path::{Component, Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Setup,
    Frozen,
    Ready,
}

pub(crate) struct Closure {
    write: bool,
    stage: Cell<Stage>,
    measurements: Cell<usize>,
    captures: Cell<usize>,
    late_attempts: Cell<usize>,
    files: RefCell<BTreeSet<PathBuf>>,
    command: String,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::backend::gpu) struct Profile {
    pub linear: BTreeSet<LinearShape>,
    pub pairs: Pairs,
    pub attention: Vec<Attention>,
    capacity: usize,
    small_rows: usize,
    budget: Option<usize>,
    model: String,
    draft: Option<String>,
}

type Pairs = BTreeSet<(usize, usize)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(in crate::backend::gpu) enum Attention {
    Decode,
    Draft,
    Verify,
    Tree,
}

fn attention(budget: Option<SpecBudget>) -> Vec<Attention> {
    let mut kinds = vec![Attention::Decode];
    if let Some(budget) = budget {
        kinds.push(Attention::Draft);
        kinds.push(if budget.is_tree() {
            Attention::Tree
        } else {
            Attention::Verify
        });
    }
    kinds
}

#[derive(PartialEq, Eq, Serialize, Deserialize)]
struct Manifest<K> {
    schema: u32,
    key: K,
    profile: Profile,
    files: Vec<(String, String)>,
}

pub(in crate::backend::gpu) fn write_cache(path: &Path, value: &impl Serialize) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)?;
    let temporary = path.with_extension(format!("tmp-{}", std::process::id()));
    let mut file = fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        file.write_all(&bytes)?;
        file.sync_all()?;
        fs::rename(&temporary, path)?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = result {
        fs::remove_file(&temporary).with_context(|| {
            format!(
                "remove cache temporary {} after {error:#}",
                temporary.display()
            )
        })?;
        return Err(error);
    }
    #[cfg(unix)]
    if let Some(parent) = path.parent() {
        let dir = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        fs::File::open(dir)
            .and_then(|d| d.sync_all())
            .with_context(|| format!("sync cache directory {}", dir.display()))?;
    }
    Ok(())
}

/// Reads a JSON cache record when present and matching `expected_schema`.
/// `NotFound` or another `schema` version returns `Ok(None)`; unreadable or corrupt JSON errors naming `path`.
pub(in crate::backend::gpu) fn read_optional_cache_schema<T: serde::de::DeserializeOwned>(
    path: &Path,
    expected_schema: u32,
) -> Result<Option<T>> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("read cache {}", path.display()));
        }
    };
    let value: serde_json::Value = serde_json::from_slice(&bytes)
        .with_context(|| format!("parse cache {}", path.display()))?;
    if let Some(schema) = value.get("schema").and_then(serde_json::Value::as_u64)
        && schema != u64::from(expected_schema)
    {
        return Ok(None);
    }
    let record = serde_json::from_value::<T>(value)
        .with_context(|| format!("parse cache {}", path.display()))?;
    Ok(Some(record))
}

pub(in crate::backend::gpu) fn hash(bytes: &[u8]) -> String {
    let mut hash = DefaultHasher::new();
    hash.write(bytes);
    format!("{:016x}", hash.finish())
}

pub(in crate::backend::gpu) fn small_rows(chunk: usize, capacity: usize) -> usize {
    chunk.min(capacity).min(16)
}

pub(in crate::backend::gpu) fn injection_limit(small_rows: usize, verify_rows: usize) -> usize {
    small_rows.max(verify_rows)
}

pub(in crate::backend::gpu) fn forward_rows(
    small_rows: usize,
    budget: Option<SpecBudget>,
    draft: Option<&crate::models::dspark::DraftConfig>,
) -> Result<BTreeSet<usize>> {
    let mut rows = (1..=small_rows).collect::<BTreeSet<_>>();
    if let Some(budget) = budget {
        let draft = draft.context("draft geometry missing from forward-row declaration")?;
        rows.insert(draft.block_size);
        rows.insert(if budget.is_tree() {
            budget.rows()
        } else {
            draft.verify_rows()?
        });
    }
    Ok(rows)
}

#[cfg(feature = "cuda")]
fn draft_shapes(
    draft: &crate::models::dspark::DraftConfig,
    injection_rows: usize,
) -> (BTreeSet<LinearShape>, Pairs) {
    let rows = draft.block_size;
    let h = draft.hidden_size;
    let f = draft.intermediate_size;
    let roles = [
        (rows, draft.qkv_dim(), h),
        (rows, h, h),
        (rows, 2 * f, h),
        (rows, h, f),
        (rows, draft.vocab_size, h),
        (1, draft.vocab_size, draft.markov_rank),
    ]
    .into_iter()
    .chain(
        (1..=injection_rows)
            .flat_map(|rows| [(rows, h, draft.capture_width()), (rows, draft.kv_dim(), h)]),
    );
    let all: BTreeSet<_> = roles
        .map(|(rows, output, input)| LinearShape {
            rows,
            output,
            input,
        })
        .collect();
    let pairs = all.iter().map(|s| (s.output, s.input)).collect();
    let linear = all
        .into_iter()
        .filter(|shape| crate::backend::gpu::ops::linear::calibrate::supports(*shape))
        .collect();
    (linear, pairs)
}

#[cfg(feature = "cuda")]
fn shapes(
    c: &Config,
    small_rows: usize,
    budget: Option<SpecBudget>,
    draft: Option<&crate::models::dspark::DraftConfig>,
) -> Result<(BTreeSet<LinearShape>, Pairs)> {
    let mut linear = BTreeSet::new();
    let mut pairs = BTreeSet::new();
    let mut add = |rows, output, input| {
        pairs.insert((output, input));
        let shape = LinearShape {
            rows,
            output,
            input,
        };
        if crate::backend::gpu::ops::linear::calibrate::supports(shape) {
            linear.insert(shape);
        }
    };
    for rows in forward_rows(small_rows, budget, draft)? {
        for (output, input) in [
            (c.qkv_dim(), c.hidden_size),
            (c.hidden_size, c.hidden_size),
            (2 * c.intermediate_size, c.hidden_size),
            (c.hidden_size, c.intermediate_size),
        ] {
            add(rows, output, input);
        }
    }
    add(1, c.vocab_size, c.hidden_size);
    if let Some(budget) = budget {
        let draft = draft.context("draft config missing from closure declaration")?;
        let verify_rows = if budget.is_tree() {
            budget.rows()
        } else {
            draft.verify_rows()?
        };
        add(verify_rows, c.vocab_size, c.hidden_size);
        let (draft_linear, draft_pairs) =
            draft_shapes(draft, injection_limit(small_rows, draft.verify_rows()?));
        linear.extend(draft_linear);
        pairs.extend(draft_pairs);
    }
    Ok((linear, pairs))
}

impl Profile {
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn draft(
        config: &crate::models::dspark::DraftConfig,
        capacity: usize,
        rows: usize,
        model: &Path,
        draft: &Path,
    ) -> Result<Self> {
        ensure!(
            config.head_dim == 256 && rows >= config.verify_rows()? && rows <= capacity,
            "hybrid draft calibration geometry exceeds its workspace"
        );
        let small_rows = small_rows(rows, capacity);
        let (linear, pairs) =
            draft_shapes(config, injection_limit(small_rows, config.verify_rows()?));
        Ok(Self {
            linear,
            pairs,
            attention: Vec::new(),
            capacity,
            small_rows,
            budget: Some(config.verify_rows()?),
            model: hash(&fs::read(model.join("config.json"))?),
            draft: Some(hash(&fs::read(draft.join("config.json"))?)),
        })
    }
    #[cfg(feature = "cuda")]
    pub fn new(
        c: &Config,
        capacity: usize,
        chunk: usize,
        budget: Option<SpecBudget>,
        model: &Path,
        draft: Option<&Path>,
        draft_config: Option<&crate::models::dspark::DraftConfig>,
    ) -> Result<Self> {
        let small_rows = small_rows(chunk, capacity);
        ensure!(small_rows > 0, "empty profile row bound");
        let (linear, pairs) = shapes(c, small_rows, budget, draft_config)?;
        Ok(Self {
            linear,
            pairs,
            attention: attention(budget),
            capacity,
            small_rows,
            budget: budget
                .map(|b| {
                    if b.is_tree() {
                        Ok(b.rows())
                    } else {
                        draft_config
                            .context("draft geometry missing from chain profile")?
                            .verify_rows()
                    }
                })
                .transpose()?,
            model: hash(&fs::read(model.join("config.json"))?),
            draft: draft
                .map(|p| fs::read(p.join("config.json")).map(|b| hash(&b)))
                .transpose()?,
        })
    }
    #[cfg(feature = "cuda")]
    pub fn path(&self, dir: &Path, key: &CacheKey) -> Result<PathBuf> {
        Ok(dir.join(format!(
            "closure-v1-{}-{}.json",
            key.tag(),
            hash(&serde_json::to_vec(self)?)
        )))
    }
}

impl Closure {
    pub fn new(write: bool, command: String) -> Self {
        Self {
            write,
            stage: Cell::new(Stage::Setup),
            measurements: Cell::new(0),
            captures: Cell::new(0),
            late_attempts: Cell::new(0),
            files: RefCell::new(BTreeSet::new()),
            command,
        }
    }
    pub fn preflight(&self, paths: &[PathBuf]) -> Result<()> {
        if self.write {
            return Ok(());
        }
        let missing: Vec<_> = paths
            .iter()
            .filter(|p| !p.is_file())
            .map(|p| p.display().to_string())
            .collect();
        ensure!(
            missing.is_empty(),
            "missing calibration keys/files:\n{}\nrun: {}",
            missing.join("\n"),
            self.command
        );
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn require_setup(&self) -> Result<()> {
        ensure!(
            self.stage.get() == Stage::Setup,
            "dense qualification after setup"
        );
        Ok(())
    }

    pub fn access(&self, path: &Path) -> Result<bool> {
        ensure!(
            self.stage.get() == Stage::Setup,
            "calibration cache access after choices were frozen: {}",
            path.display()
        );
        self.files.borrow_mut().insert(path.to_owned());
        if path.is_file() {
            return Ok(true);
        }
        ensure!(
            self.write,
            "missing calibration key {}\nrun: {}",
            path.display(),
            self.command
        );
        Ok(false)
    }
    pub(in crate::backend::gpu) fn measurement(&self) -> Result<()> {
        if self.stage.get() != Stage::Setup || !self.write {
            if self.stage.get() == Stage::Ready {
                self.late_attempts.set(self.late_attempts.get() + 1);
            }
            anyhow::bail!(
                "calibration measurement is forbidden in ordinary startup or after freeze; run: {}",
                self.command
            );
        }
        self.measurements.set(self.measurements.get() + 1);
        Ok(())
    }
    fn before_ready(&self, action: &str) -> Result<()> {
        if self.stage.get() == Stage::Ready {
            self.late_attempts.set(self.late_attempts.get() + 1);
        }
        ensure!(
            self.stage.get() == Stage::Frozen,
            "{action} requires frozen choices and must precede Ready"
        );
        Ok(())
    }
    pub fn bind_fixed(&self) -> Result<()> {
        if self.stage.get() == Stage::Ready {
            self.late_attempts.set(self.late_attempts.get() + 1);
        }
        ensure!(
            self.stage.get() == Stage::Setup || self.stage.get() == Stage::Frozen,
            "fixed operator binding must precede Ready"
        );
        Ok(())
    }
    pub fn capture(&self) -> Result<()> {
        self.before_ready("production Graph capture")?;
        self.captures.set(self.captures.get() + 1);
        Ok(())
    }
    /// A fixed operator plan has no measured choices or calibration files.
    pub fn freeze_fixed(&self) -> Result<()> {
        ensure!(
            self.stage.get() == Stage::Setup
                && self.measurements.get() == 0
                && self.files.borrow().is_empty(),
            "fixed plan cannot reuse measured calibration"
        );
        self.stage.set(Stage::Frozen);
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"fixed_operator_closure":{"selection_source":"fixed","measurements":0,"files":0}})
            );
        }
        Ok(())
    }
    #[cfg(feature = "cuda")]
    pub(in crate::backend::gpu) fn finish(
        &self,
        profile: Profile,
        dir: &Path,
        key: CacheKey,
    ) -> Result<()> {
        let path = profile.path(dir, &key)?;
        self.finish_with_key(profile, path, key)
    }
    pub(in crate::backend::gpu) fn finish_with_key<
        K: Serialize + for<'de> Deserialize<'de> + PartialEq,
    >(
        &self,
        profile: Profile,
        path: PathBuf,
        key: K,
    ) -> Result<()> {
        ensure!(
            self.stage.get() == Stage::Setup,
            "closure was already frozen"
        );
        let files = self
            .files
            .borrow()
            .iter()
            .map(|p| {
                Ok((
                    p.file_name()
                        .context("cache filename missing")?
                        .to_str()
                        .context("cache filename is not UTF-8")?
                        .to_owned(),
                    hash(&fs::read(p)?),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let manifest = Manifest {
            schema: 1,
            key,
            profile,
            files,
        };
        if self.write {
            write_cache(&path, &manifest)?;
        } else {
            let expected: Manifest<K> = serde_json::from_slice(
                &fs::read(&path).with_context(|| format!("read closure {}", path.display()))?,
            )?;
            ensure!(
                expected == manifest,
                "calibration closure identity/files mismatch: {}\nrun: {}",
                path.display(),
                self.command
            );
        }
        self.stage.set(Stage::Frozen);
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"calibration_closure":{"path":path,"linear_keys":manifest.profile.linear.len(),"measurements":self.measurements.get(),"files":manifest.files.len(),"write":self.write}})
            );
        }
        Ok(())
    }
    pub fn ready(&self, started: Instant) -> Result<()> {
        ensure!(
            self.stage.get() == Stage::Frozen && self.late_attempts.get() == 0,
            "invalid Ready transition"
        );
        ensure!(
            self.write || self.measurements.get() == 0,
            "ordinary startup measured candidates"
        );
        self.stage.set(Stage::Ready);
        self.assert_ready()?;
        if crate::backend::diagnostics_enabled() {
            eprintln!(
                "{}",
                serde_json::json!({"backend_ready":{"wall_ms":started.elapsed().as_secs_f64()*1000.0,"measurements":self.measurements.get(),"production_captures":self.captures.get(),"late_attempts":self.late_attempts.get()}})
            );
        }
        Ok(())
    }
    pub fn assert_ready(&self) -> Result<()> {
        ensure!(
            self.stage.get() == Stage::Ready && self.late_attempts.get() == 0,
            "backend is not Ready or attempted late setup"
        );
        Ok(())
    }
    pub(in crate::backend::gpu) fn expect_captures(&self, expected: usize) -> Result<()> {
        ensure!(
            self.captures.get() == expected,
            "production Graph closure incomplete: expected {expected}, captured {}",
            self.captures.get()
        );
        Ok(())
    }
}

pub fn runtime_dir(path: &Path, model: &Path, create: bool) -> Result<PathBuf> {
    let full = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let mut parent = full.as_path();
    let mut suffix = Vec::new();
    while !parent.exists() {
        suffix.push(
            parent
                .file_name()
                .context("invalid runtime directory")?
                .to_os_string(),
        );
        parent = parent
            .parent()
            .context("runtime directory has no existing ancestor")?;
    }
    let mut resolved = parent.canonicalize()?;
    for part in suffix.iter().rev() {
        resolved.push(part);
    }
    let model = model.canonicalize()?;
    ensure!(
        !resolved.starts_with(&model)
            && !resolved
                .components()
                .any(|c| matches!(c, Component::Normal(p) if p == "models")),
        "runtime directory must be outside all readonly models directories"
    );
    if create {
        std::fs::create_dir_all(&resolved)?;
    }
    ensure!(
        !resolved.exists() || resolved.is_dir(),
        "runtime path is not a directory"
    );
    Ok(resolved)
}

#[cfg(feature = "rocm")]
impl Profile {
    pub(in crate::backend::gpu) fn hip_hybrid(
        mut linear: BTreeSet<LinearShape>,
        capacity: usize,
        workspace_rows: usize,
        model: &Path,
        draft: Option<(&crate::models::dspark::DraftConfig, &Path, usize)>,
    ) -> Result<Self> {
        ensure!(
            workspace_rows > 0 && workspace_rows <= capacity,
            "HIP hybrid profile workspace exceeds capacity"
        );
        if let Some((draft, _, context_rows)) = draft {
            ensure!(
                context_rows >= draft.verify_rows()? && context_rows <= capacity,
                "HIP hybrid draft workspace exceeds capacity"
            );
            let buckets = (1..=u32::try_from(context_rows)?)
                .map(|rows| {
                    crate::backend::gpu::engine::bucketed_prefill_rows(rows, context_rows as u32)
                })
                .collect::<Result<BTreeSet<_>>>()?;
            for rows in buckets {
                for (output, input) in [
                    (draft.hidden_size, draft.capture_width()),
                    (draft.kv_dim(), draft.hidden_size),
                ] {
                    linear.insert(LinearShape {
                        rows: rows as usize,
                        output,
                        input,
                    });
                }
            }
            for (output, input) in [
                (draft.qkv_dim(), draft.hidden_size),
                (draft.hidden_size, draft.hidden_size),
                (2 * draft.intermediate_size, draft.hidden_size),
                (draft.hidden_size, draft.intermediate_size),
                (draft.vocab_size, draft.hidden_size),
                (draft.vocab_size, draft.markov_rank),
            ] {
                linear.insert(LinearShape {
                    rows: 1,
                    output,
                    input,
                });
            }
            linear = linear
                .into_iter()
                .map(|shape| LinearShape {
                    rows: if shape.rows <= crate::plan::linear::MAX_SKINNY_ROWS {
                        1
                    } else {
                        shape.rows
                    },
                    ..shape
                })
                .collect();
        }
        Ok(Self {
            pairs: linear.iter().map(|s| (s.output, s.input)).collect(),
            linear,
            attention: vec![Attention::Decode],
            capacity,
            small_rows: workspace_rows,
            budget: draft.map(|_| SpecBudget::Chain.rows()),
            model: hash(&fs::read(model.join("config.json"))?),
            draft: draft
                .map(|(_, path, _)| fs::read(path.join("config.json")).map(|v| hash(&v)))
                .transpose()?,
        })
    }

    pub(in crate::backend::gpu) fn hip(
        c: &Config,
        capacity: usize,
        chunk: usize,
        model: &Path,
        budget: Option<SpecBudget>,
        draft_path: Option<&Path>,
    ) -> Result<Self> {
        let draft = draft_path
            .map(|path| crate::models::dspark::DraftConfig::read(path, c))
            .transpose()?;
        ensure!(
            draft.is_some() == budget.is_some(),
            "HIP draft/budget profile mismatch"
        );
        let verify_rows = draft
            .as_ref()
            .map(|d| d.verify_rows())
            .transpose()?
            .unwrap_or(1);
        let workspace =
            crate::backend::gpu::engine::spec_workspace_rows(chunk, budget, verify_rows);
        ensure!(
            workspace <= capacity,
            "HIP profile workspace exceeds capacity"
        );
        let bucket = |rows: usize| -> Result<usize> {
            Ok(crate::backend::gpu::engine::bucketed_prefill_rows(
                u32::try_from(rows)?,
                u32::try_from(workspace)?,
            )? as usize)
        };
        let small_rows = small_rows(chunk, capacity);
        let rows = (1..=workspace)
            .map(bucket)
            .collect::<Result<BTreeSet<_>>>()?;
        let mut linear = BTreeSet::new();
        for &rows in &rows {
            for (output, input) in [
                (c.qkv_dim(), c.hidden_size),
                (c.hidden_size, c.hidden_size),
                (2 * c.intermediate_size, c.hidden_size),
                (c.hidden_size, c.intermediate_size),
            ] {
                linear.insert(LinearShape {
                    rows,
                    output,
                    input,
                });
            }
        }
        linear.insert(LinearShape {
            rows: bucket(1)?,
            output: c.vocab_size,
            input: c.hidden_size,
        });
        if let Some(draft) = &draft {
            let budget = budget.context("HIP draft profile lacks a spec budget")?;
            let verify = bucket(if budget.is_tree() {
                budget.rows()
            } else {
                verify_rows
            })?;
            for (output, input) in [
                (c.qkv_dim(), c.hidden_size),
                (c.hidden_size, c.hidden_size),
                (2 * c.intermediate_size, c.hidden_size),
                (c.hidden_size, c.intermediate_size),
                (c.vocab_size, c.hidden_size),
            ] {
                linear.insert(LinearShape {
                    rows: verify,
                    output,
                    input,
                });
            }
            for (requested, output, input) in [
                (draft.block_size, draft.qkv_dim(), draft.hidden_size),
                (draft.block_size, draft.hidden_size, draft.hidden_size),
                (
                    draft.block_size,
                    2 * draft.intermediate_size,
                    draft.hidden_size,
                ),
                (draft.block_size, draft.hidden_size, draft.intermediate_size),
                (draft.block_size, draft.vocab_size, draft.hidden_size),
                (1, draft.vocab_size, draft.markov_rank),
            ] {
                linear.insert(LinearShape {
                    rows: bucket(requested)?,
                    output,
                    input,
                });
            }
            for rows in rows {
                for (output, input) in [
                    (draft.hidden_size, draft.capture_width()),
                    (draft.kv_dim(), draft.hidden_size),
                ] {
                    linear.insert(LinearShape {
                        rows,
                        output,
                        input,
                    });
                }
            }
        }
        Ok(Self {
            pairs: linear.iter().map(|s| (s.output, s.input)).collect(),
            linear,
            attention: attention(budget),
            capacity,
            small_rows,
            budget: budget.map(SpecBudget::rows),
            model: hash(&fs::read(model.join("config.json"))?),
            draft: draft_path
                .map(|p| std::fs::read(p.join("config.json")).map(|v| hash(&v)))
                .transpose()?,
        })
    }
}

#[cfg(test)]
mod tests;
