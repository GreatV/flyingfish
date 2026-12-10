use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

thread_local! { pub(super) static TRACK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) }; }

static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static MAX_IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
static HOLD: AtomicUsize = AtomicUsize::new(0);
static ARRIVED: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicUsize = AtomicUsize::new(0);
static SERIAL: AtomicBool = AtomicBool::new(false);

// `arrived` and `released` stay through `leave`. `reset` clears them.
pub(super) fn enter() {
    let now = IN_FLIGHT.fetch_add(1, Ordering::SeqCst) + 1;
    MAX_IN_FLIGHT.fetch_max(now, Ordering::SeqCst);
    if SERIAL.load(Ordering::SeqCst) {
        return;
    }
    let hold = HOLD.load(Ordering::SeqCst);
    if hold <= 1 {
        return;
    }
    let ticket = ARRIVED.fetch_add(1, Ordering::SeqCst) + 1;
    if ticket >= hold {
        RELEASED.store(ticket, Ordering::SeqCst);
        return;
    }
    while RELEASED.load(Ordering::SeqCst) < hold && HOLD.load(Ordering::SeqCst) >= hold {
        std::thread::yield_now();
    }
}

pub(super) fn leave() {
    IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
}

pub(super) fn reset() {
    IN_FLIGHT.store(0, Ordering::SeqCst);
    MAX_IN_FLIGHT.store(0, Ordering::SeqCst);
    ARRIVED.store(0, Ordering::SeqCst);
    RELEASED.store(0, Ordering::SeqCst);
}

pub(super) fn max_in_flight() -> usize {
    MAX_IN_FLIGHT.load(Ordering::SeqCst)
}

pub(super) fn hold(n: usize) {
    HOLD.store(n, Ordering::SeqCst);
}

pub(super) fn force_serial(on: bool) {
    SERIAL.store(on, Ordering::SeqCst);
}

pub(super) fn serial() -> bool {
    SERIAL.load(Ordering::SeqCst)
}
