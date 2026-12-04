//! Internal scoped-parallelism backend.
//!
//! - With `feature = "rayon"` (enabled by default): executes via [`rayon::in_place_scope`],
//!   running the outer closure on the calling thread (preserving non-`Send` cooperative
//!   cancellation callbacks) while scheduling spawned tasks onto the active Rayon thread
//!   pool (cooperating with caller-owned `rayon::ThreadPool::install` pools with zero
//!   per-stage OS thread spawning).
//! - Without `feature = "rayon"` (`--no-default-features`): executes sequentially inline on
//!   the calling thread with zero OS-thread dependencies (WASM-friendly).
//!
//! Both paths produce **100% bit-exact** identical outputs (`1T == NT`).

#[cfg(not(feature = "rayon"))]
use core::marker::PhantomData;

/// Scoped task spawner backed by [`rayon::Scope`] (or inline sequential execution when
/// the `rayon` feature is disabled).
#[cfg(feature = "rayon")]
pub(crate) struct Scope<'scope, 'env: 'scope> {
    inner: &'scope rayon::Scope<'env>,
}

/// Scoped task spawner backed by inline sequential execution when `rayon` is disabled.
#[cfg(not(feature = "rayon"))]
pub(crate) struct Scope<'scope, 'env: 'scope> {
    _marker: PhantomData<&'scope &'env ()>,
}

impl<'scope, 'env: 'scope> Scope<'scope, 'env> {
    /// Spawn a task guaranteed to finish before the enclosing [`scope`] returns.
    #[inline]
    pub(crate) fn spawn<F>(&self, f: F)
    where
        F: FnOnce() + Send + 'env,
    {
        #[cfg(feature = "rayon")]
        self.inner.spawn(move |_| f());

        #[cfg(not(feature = "rayon"))]
        f();
    }
}

/// Execute `f` on the current thread with a scoped task spawner that joins all spawned
/// tasks before returning.
#[inline]
pub(crate) fn scope<'env, F, R>(f: F) -> R
where
    F: for<'scope> FnOnce(&Scope<'scope, 'env>) -> R,
{
    #[cfg(feature = "rayon")]
    {
        rayon::in_place_scope(|s| f(&Scope { inner: s }))
    }

    #[cfg(not(feature = "rayon"))]
    {
        f(&Scope {
            _marker: PhantomData,
        })
    }
}

#[cfg(all(test, feature = "rayon"))]
mod tests {
    use crate::image::resolve_threads;

    #[test]
    fn rayon_custom_pool_resolve_threads_and_no_deadlock_on_one_thread() {
        for pool_threads in [1_usize, 2, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(pool_threads)
                .build()
                .unwrap();
            let observed = pool.install(|| {
                let resolved = resolve_threads(0);
                let mut results = [0_usize; 8];
                super::scope(|s| {
                    for (idx, slot) in results.iter_mut().enumerate() {
                        s.spawn(move || {
                            *slot = idx * 3 + 1;
                        });
                    }
                });
                assert_eq!(results, [1, 4, 7, 10, 13, 16, 19, 22]);
                resolved
            });
            assert_eq!(observed, pool_threads);
        }
    }
}
