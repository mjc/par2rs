#![cfg(not(feature = "nix-build"))]

use par2rs::create::backend::CreateRecoveryBackend;
use par2rs::create::{CreateContextBuilder, SilentCreateReporter};
use par2rs::reed_solomon::{Galois16, RecoveryBlockEncoder};
use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;

struct CountingAllocator;

static ALLOC_TEST_LOCK: Mutex<()> = Mutex::new(());
static ALLOCATIONS_ENABLED: AtomicBool = AtomicBool::new(false);
static ALLOCATION_COUNT: AtomicUsize = AtomicUsize::new(0);
static ALLOCATED_BYTES: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if ALLOCATIONS_ENABLED.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if ALLOCATIONS_ENABLED.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if ALLOCATIONS_ENABLED.load(Ordering::Relaxed) {
            ALLOCATION_COUNT.fetch_add(1, Ordering::Relaxed);
            ALLOCATED_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

fn measure_allocations<F, R>(f: F) -> (usize, usize, R)
where
    F: FnOnce() -> R,
{
    struct ResetOnDrop;
    impl Drop for ResetOnDrop {
        fn drop(&mut self) {
            ALLOCATIONS_ENABLED.store(false, Ordering::SeqCst);
        }
    }

    ALLOCATION_COUNT.store(0, Ordering::Relaxed);
    ALLOCATED_BYTES.store(0, Ordering::Relaxed);
    ALLOCATIONS_ENABLED.store(true, Ordering::SeqCst);
    let _reset = ResetOnDrop;
    let result = f();
    drop(_reset);
    (
        ALLOCATION_COUNT.load(Ordering::Relaxed),
        ALLOCATED_BYTES.load(Ordering::Relaxed),
        result,
    )
}

fn count_allocations_during_create(
    source_path: &Path,
    output_path: &Path,
    memory_limit: Option<usize>,
) -> usize {
    let mut builder = CreateContextBuilder::new()
        .output_name(output_path.to_string_lossy().to_string())
        .source_files(vec![source_path.to_path_buf()])
        .block_size(1024)
        .recovery_block_count(2)
        .thread_count(1)
        .reporter(Box::new(SilentCreateReporter));

    if let Some(limit) = memory_limit {
        builder = builder.memory_limit(limit);
    }

    let mut context = builder.build().unwrap();
    let (allocs, _, result) = measure_allocations(|| context.create());
    result.unwrap();
    allocs
}

#[test]
fn create_hot_path_allocations_do_not_scale_with_chunk_count() {
    let _guard = ALLOC_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let tmp = tempfile::tempdir().unwrap();
    let source_path = tmp.path().join("source.bin");
    let data: Vec<u8> = (0..4096).map(|i| (i % 251) as u8).collect();
    std::fs::write(&source_path, data).unwrap();

    let one_chunk =
        count_allocations_during_create(&source_path, &tmp.path().join("one.par2"), None);
    let multi_chunk =
        count_allocations_during_create(&source_path, &tmp.path().join("multi.par2"), Some(24));

    let allowed_growth = (one_chunk / 2).max(64);
    assert!(
        multi_chunk <= one_chunk + allowed_growth,
        "multi-chunk create allocations scaled with chunk count: one={one_chunk}, multi={multi_chunk}, allowed_growth={allowed_growth}"
    );
}

#[test]
fn create_backend_setup_and_hot_path_stay_bounded() {
    let _guard = ALLOC_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // Warm one-time process-global GF table before measuring backend setup.
    let _ = Galois16::new(3).pow(5);

    let source_count = 2000;
    let recovery_count = 200;
    let chunk_len = 64;
    let encoder = RecoveryBlockEncoder::new(chunk_len, source_count);

    let (setup_allocs, setup_bytes, mut backend) = measure_allocations(|| {
        CreateRecoveryBackend::new(encoder.base_values(), 0, recovery_count, chunk_len)
    });

    assert!(
        setup_allocs <= 512,
        "CreateRecoveryBackend::new performed too many heap allocations: {setup_allocs}"
    );
    assert!(
        setup_bytes <= 2 * 1024 * 1024,
        "CreateRecoveryBackend::new allocated too much memory for 2000x200 matrix: {setup_bytes} bytes"
    );

    let mut recovery_blocks = backend.recovery_blocks(chunk_len);
    let input = vec![0x5Au8; chunk_len];
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();

    pool.install(|| {
        // Warm Rayon pool state once before asserting zero hot-path allocations.
        backend.begin_chunk(chunk_len);
        for src in 0..13 {
            backend.add_input(src, &input);
        }
        backend.finish_chunk(&mut recovery_blocks, chunk_len);
        for (_, data) in &mut recovery_blocks {
            data.clear();
        }

        let (hot_allocs, hot_bytes, ()) = measure_allocations(|| {
            backend.begin_chunk(chunk_len);
            for src in 0..25 {
                backend.add_input(src, &input);
            }
            backend.finish_chunk(&mut recovery_blocks, chunk_len);
        });

        assert_eq!(
            hot_allocs, 0,
            "CreateRecoveryBackend hot path must perform zero heap allocations, got {hot_allocs} ({hot_bytes} bytes)"
        );
        assert_eq!(hot_bytes, 0);
    });
}
