use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    ffi::OsStr,
    fs, io,
    path::{Component, Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    thread,
};

pub const CACHE_SCHEMA: &str = "ff-kernel-cache-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArtifactKind {
    Cubin,
    Hsaco,
    Archive,
}

impl ArtifactKind {
    pub fn valid(self, bytes: &[u8]) -> bool {
        match self {
            Self::Cubin => bytes.starts_with(b"\x7fELF"),
            Self::Hsaco => bytes.starts_with(b"__CLANG_OFFLOAD_BUNDLE__"),
            Self::Archive => bytes.starts_with(b"!<arch>\n"),
        }
    }
}

pub struct Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Default for Hasher {
    fn default() -> Self {
        Self::new()
    }
}

impl Hasher {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    pub fn new() -> Self {
        Self {
            state: Self::H0,
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn update_framed(&mut self, bytes: &[u8]) {
        self.update(&(bytes.len() as u64).to_le_bytes());
        self.update(bytes);
    }

    pub fn update_str(&mut self, s: &str) {
        self.update_framed(s.as_bytes());
    }

    pub fn finish_hex(mut self) -> String {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            let rem = 64 - self.buf_len;
            self.update(&pad[..rem]);
        }
        let zeros = 56 - self.buf_len;
        if zeros > 0 {
            let pad = [0u8; 56];
            self.update(&pad[..zeros]);
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut hex = String::with_capacity(64);
        for word in self.state {
            for shift in (0..8).rev() {
                let nibble = ((word >> (shift * 4)) & 0xf) as u8;
                hex.push(if nibble < 10 {
                    (b'0' + nibble) as char
                } else {
                    (b'a' + (nibble - 10)) as char
                });
            }
        }
        hex
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for (dst, chunk) in w.iter_mut().zip(block.as_chunks::<4>().0) {
            *dst = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &wi) in Self::K.iter().zip(&w) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k)
                .wrapping_add(wi);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        let next = [a, b, c, d, e, f, g, h];
        for (dst, add) in self.state.iter_mut().zip(next) {
            *dst = dst.wrapping_add(add);
        }
    }
}

pub fn resolve_cache_dir(out_dir: &Path, env_val: Option<&OsStr>) -> Option<PathBuf> {
    if let Some(value) = env_val {
        let trimmed = value.to_string_lossy().trim().to_ascii_lowercase();
        if trimmed.is_empty() || matches!(trimmed.as_str(), "0" | "off" | "none" | "false") {
            return None;
        }
        return Some(PathBuf::from(value));
    }
    if out_dir.file_name() != Some(OsStr::new("out")) {
        return None;
    }
    let build_dir = out_dir.parent()?.parent()?;
    if build_dir.file_name() != Some(OsStr::new("build")) {
        return None;
    }
    let target_root = build_dir.parent()?.parent()?;
    Some(target_root.join("ff-kernel-cache"))
}

pub fn worker_count(
    num_jobs: Option<&OsStr>,
    cargo_jobs: Option<&OsStr>,
    task_count: usize,
) -> usize {
    if task_count <= 1 {
        return 1;
    }
    let parse_positive = |v: Option<&OsStr>| {
        v.and_then(OsStr::to_str)
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&n| n > 0)
    };
    let requested = parse_positive(num_jobs)
        .or_else(|| parse_positive(cargo_jobs))
        .unwrap_or_else(|| {
            thread::available_parallelism()
                .map(usize::from)
                .unwrap_or(1)
        });
    requested.clamp(1, task_count)
}

fn normalize_rel(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::Normal(_)) => {
                    out.pop();
                }
                Some(Component::RootDir | Component::Prefix(_)) => {}
                _ => out.push(comp),
            },
            other => out.push(other),
        }
    }
    out
}

fn canonical_key(path: &Path, base_root: &Path) -> String {
    let rel = path.strip_prefix(base_root).unwrap_or(path);
    rel.to_string_lossy().replace('\\', "/")
}

fn strip_c_comments(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i] == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            out.push(' ');
            i += 2;
            while i < bytes.len() {
                if bytes[i] == b'*' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                    i += 2;
                    break;
                }
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
        } else if bytes[i] == b'"' {
            out.push('"');
            i += 1;
            while i < bytes.len() {
                let ch = text[i..].chars().next().expect("valid utf-8 boundary");
                out.push(ch);
                i += ch.len_utf8();
                if ch == '\\' && i < bytes.len() {
                    let esc = text[i..].chars().next().expect("valid utf-8 boundary");
                    out.push(esc);
                    i += esc.len_utf8();
                } else if ch == '"' || ch == '\n' {
                    break;
                }
            }
        } else {
            let ch = text[i..].chars().next().expect("valid utf-8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn parse_include(line: &str) -> Option<(bool, &str)> {
    let rest = line.trim_start().strip_prefix('#')?.trim_start();
    let rest = rest.strip_prefix("include")?;
    let first = rest.as_bytes().first()?;
    if !matches!(*first, b' ' | b'\t' | b'"' | b'<') {
        return None;
    }
    let rest = rest.trim_start();
    if let Some(after) = rest.strip_prefix('"') {
        let end = after.find('"')?;
        Some((true, &after[..end]))
    } else if let Some(after) = rest.strip_prefix('<') {
        let end = after.find('>')?;
        Some((false, &after[..end]))
    } else {
        None
    }
}

fn collect_translation_unit(
    base_root: &Path,
    root_file: &Path,
    include_dirs: &[&Path],
) -> io::Result<(String, BTreeMap<String, Vec<u8>>)> {
    let base_canon = base_root.canonicalize()?;
    let root_canon = root_file.canonicalize()?;
    let root_key = canonical_key(&root_canon, &base_canon);
    let mut visited = BTreeSet::new();
    let mut queue = VecDeque::new();
    let mut files = BTreeMap::new();
    visited.insert(root_canon.clone());
    queue.push_back(root_canon);

    while let Some(path) = queue.pop_front() {
        let bytes = fs::read(&path)?;
        let text = String::from_utf8_lossy(&bytes);
        let stripped = strip_c_comments(&text);
        let parent = path.parent().unwrap_or(base_canon.as_path());
        for line in stripped.lines() {
            let trimmed = line.trim_start();
            if let Some(after_hash) = trimmed.strip_prefix('#') {
                let after_hash = after_hash.trim_start();
                if let Some(after_inc) = after_hash.strip_prefix("include")
                    && after_inc
                        .as_bytes()
                        .first()
                        .is_some_and(|b| matches!(*b, b' ' | b'\t' | b'"' | b'<'))
                {
                    let Some((quoted, target)) = parse_include(line) else {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            format!(
                                "computed #include unsupported for cache in {}: {trimmed}",
                                path.display()
                            ),
                        ));
                    };
                    let mut found = None;
                    if quoted {
                        let candidate = normalize_rel(&parent.join(target));
                        if candidate.is_file() {
                            found = Some(candidate);
                        }
                    }
                    if found.is_none() {
                        for dir in include_dirs {
                            let candidate = normalize_rel(&dir.join(target));
                            if candidate.is_file() {
                                found = Some(candidate);
                                break;
                            }
                        }
                    }
                    if let Some(dep) = found {
                        let dep_canon = dep.canonicalize()?;
                        if visited.insert(dep_canon.clone()) {
                            queue.push_back(dep_canon);
                        }
                    } else if quoted {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            format!(
                                "unresolved local #include \"{target}\" in {}",
                                path.display()
                            ),
                        ));
                    }
                }
            }
        }
        files.insert(canonical_key(&path, &base_canon), bytes);
    }
    Ok((root_key, files))
}

pub fn hash_translation_unit(
    hasher: &mut Hasher,
    base_root: &Path,
    root_file: &Path,
    include_dirs: &[&Path],
) -> io::Result<Vec<String>> {
    let (root_key, files) = collect_translation_unit(base_root, root_file, include_dirs)?;
    hasher.update_str(&root_key);
    let mut deps = Vec::with_capacity(files.len());
    for (rel, bytes) in files {
        hasher.update_str(&rel);
        hasher.update_framed(&bytes);
        deps.push(rel);
    }
    Ok(deps)
}

pub fn hash_directory_tree(
    hasher: &mut Hasher,
    base_root: &Path,
    dir: &Path,
    skip_dirs: &[&str],
) -> io::Result<Vec<String>> {
    let base_canon = base_root.canonicalize()?;
    let dir_canon = dir.canonicalize()?;
    let mut files = BTreeMap::new();
    let mut stack = vec![dir_canon];
    while let Some(cur) = stack.pop() {
        for entry in fs::read_dir(&cur)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_symlink() {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "symlink unsupported in cache tree: {}",
                        entry.path().display()
                    ),
                ));
            }
            let path = entry.path();
            if kind.is_dir() {
                let name = entry.file_name();
                if skip_dirs.iter().any(|skip| name == OsStr::new(skip)) {
                    continue;
                }
                stack.push(path);
            } else if kind.is_file() {
                files.insert(canonical_key(&path, &base_canon), path);
            }
        }
    }
    let mut deps = Vec::with_capacity(files.len());
    for (rel, path) in files {
        let bytes = fs::read(&path)?;
        hasher.update_str(&rel);
        hasher.update_framed(&bytes);
        deps.push(rel);
    }
    Ok(deps)
}

fn cache_entry_path(cache_dir: &Path, key: &str, ext: &str) -> PathBuf {
    assert!(key.len() >= 2 && key.is_ascii(), "invalid cache key: {key}");
    cache_dir.join(&key[..2]).join(format!("{key}.{ext}"))
}

pub fn try_load(
    cache_dir: &Path,
    key: &str,
    ext: &str,
    kind: ArtifactKind,
    dest: &Path,
) -> io::Result<bool> {
    let entry = cache_entry_path(cache_dir, key, ext);
    let bytes = match fs::read(&entry) {
        Ok(bytes) => bytes,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(err) => return Err(err),
    };
    if !kind.valid(&bytes) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("corrupt kernel cache entry {}", entry.display()),
        ));
    }
    if let Some(parent) = dest.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(dest, &bytes)?;
    Ok(true)
}

static TMP_SEQ: AtomicUsize = AtomicUsize::new(0);

pub fn store_atomic(
    cache_dir: &Path,
    key: &str,
    ext: &str,
    kind: ArtifactKind,
    src: &Path,
) -> io::Result<()> {
    let bytes = fs::read(src)?;
    if !kind.valid(&bytes) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing to cache invalid artifact {}", src.display()),
        ));
    }
    let entry = cache_entry_path(cache_dir, key, ext);
    let subdir = entry.parent().expect("cache entry has parent");
    fs::create_dir_all(subdir)?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = subdir.join(format!(".tmp.{key}.{}.{seq}", std::process::id()));
    if let Err(err) = fs::write(&tmp, &bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, &entry) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

pub fn run_parallel<T, F>(jobs: &[T], workers: usize, work: F) -> Result<(), String>
where
    T: Sync,
    F: Fn(usize, &T) -> Result<(), String> + Sync,
{
    if jobs.is_empty() {
        return Ok(());
    }
    let workers = workers.clamp(1, jobs.len());
    if workers == 1 {
        for job in jobs {
            work(0, job)?;
        }
        return Ok(());
    }
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let first_err: Mutex<Option<String>> = Mutex::new(None);
    thread::scope(|scope| {
        for worker_id in 0..workers {
            let next = &next;
            let failed = &failed;
            let first_err = &first_err;
            let work = &work;
            scope.spawn(move || {
                while !failed.load(Ordering::Acquire) {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= jobs.len() {
                        break;
                    }
                    if let Err(err) = work(worker_id, &jobs[idx]) {
                        let mut guard = first_err.lock().expect("parallel error lock");
                        if guard.is_none() {
                            *guard = Some(err);
                        }
                        failed.store(true, Ordering::Release);
                        break;
                    }
                }
            });
        }
    });
    match first_err.into_inner().expect("parallel error lock") {
        Some(err) => Err(err),
        None => Ok(()),
    }
}

#[cfg(test)]
#[path = "build_cache_tests.rs"]
mod tests;
