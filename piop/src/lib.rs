//! Polynomial IOP components for the Zinc+ proof system: sumcheck,
//! ideal checks, lookups, and multipoint evaluation.

pub mod combined_poly_resolver;
pub mod ideal_check;
pub mod lookup;
pub mod multipoint_eval;
pub mod projections;
pub mod random_field_sumcheck;
pub mod shift_predicate;
pub mod sumcheck;
#[cfg(test)]
pub mod test_utils;

/// Sumcheck combination function: maps MLE evaluations to a single field
/// element.
pub type CombFn<F> = Box<dyn Fn(&[F]) -> F + Send + Sync>;
