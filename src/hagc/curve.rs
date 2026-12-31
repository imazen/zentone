//! Piecewise cubic Hermite log2-gain curve and SMPTE ST 2094-50 Clause C.3.9
//! PCHIP slope computation.

use alloc::vec::Vec;
use whereat::{At, at};

use crate::math::log2f;

use super::{Error, MAX_CONTROL_POINT_X, MAX_CONTROL_POINT_Y, MAX_CONTROL_POINTS};

/// A single control point `(x, y, m)` on an HAGC log2-gain curve.
#[derive(Clone, Copy, Debug, PartialEq)]
#[non_exhaustive]
pub struct ControlPoint {
    /// Input linear value `x` (reference-white-normalized, in `[0.0, 64.0]`).
    pub x: f32,
    /// Log2 gain `y` (`output = input * 2^y`, in `[-6.0, 6.0]`).
    pub y: f32,
    /// Tangent slope `m = dy/dx` at `x` (finite).
    pub m: f32,
}

impl ControlPoint {
    /// Construct a control point `(x, y, m)` on an HAGC log2-gain curve.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, m: f32) -> Self {
        Self { x, y, m }
    }
}

/// Piecewise cubic Hermite log2-gain curve (`1..=32` control points).
#[derive(Clone, Debug, PartialEq)]
pub struct GainCurve {
    points: Vec<ControlPoint>,
    pchip_slopes: bool,
}

impl GainCurve {
    /// Construct a gain curve from explicit `(x, y, m)` control points.
    ///
    /// Enforces SMPTE ST 2094-50 §6.2.2:
    /// - `1..=32` points
    /// - finite `x ∈ [0, 64]`, finite `y ∈ [-6, 6]`, finite `m`
    /// - non-decreasing `x`, with identical `y` whenever adjacent `x` repeat
    pub fn new(points: Vec<ControlPoint>) -> Result<Self, At<Error>> {
        validate_points(&points)?;
        Ok(Self {
            points,
            pchip_slopes: false,
        })
    }

    /// Construct a gain curve from `(x, y)` pairs, computing slopes with PCHIP
    /// (SMPTE ST 2094-50 Clause C.3.9, Formulas C.7–C.10).
    pub fn from_pchip_points(xy: &[(f32, f32)]) -> Result<Self, At<Error>> {
        let mut pts: Vec<ControlPoint> = xy
            .iter()
            .map(|&(x, y)| ControlPoint { x, y, m: 0.0 })
            .collect();
        validate_points(&pts)?;
        populate_pchip_slopes(&mut pts);
        Ok(Self {
            points: pts,
            pchip_slopes: true,
        })
    }

    /// Internal constructor for synthesized RWTMO curves (pre-validated,
    /// deduplicating adjacent knots that collapse to equal `x` in `f32`).
    pub(crate) fn from_synthesized(points: Vec<ControlPoint>) -> Self {
        let mut deduped: Vec<ControlPoint> = Vec::with_capacity(points.len());
        for p in points {
            if let Some(last) = deduped.last_mut()
                && p.x <= last.x
            {
                *last = p;
                continue;
            }
            deduped.push(p);
        }
        debug_assert!(validate_points(&deduped).is_ok());
        Self {
            points: deduped,
            pchip_slopes: false,
        }
    }

    /// Control points of this gain curve.
    #[inline]
    #[must_use]
    pub fn points(&self) -> &[ControlPoint] {
        &self.points
    }

    /// Whether this curve's slopes were derived via PCHIP (Clause C.3.9).
    ///
    /// When `true`, wire serialization sets the `PCHIP Slope flag` and omits
    /// explicit slope angles for a compact payload.
    #[inline]
    #[must_use]
    pub const fn is_pchip(&self) -> bool {
        self.pchip_slopes
    }

    /// Evaluate the log2 gain `G(x)` at input `x` (SMPTE ST 2094-50 Formula (11) /
    /// ICC HAGC Annex 1).
    ///
    /// - `x <= x_0` or `x` is `NaN` → `y_0`
    /// - `x_i <= x <= x_{i+1}` → cubic Hermite segment
    /// - `x > x_{N-1}` → `y_{N-1} + log2(x_{N-1} / x)` when `x_{N-1} > 0`
    ///   (caps output at `x_{N-1} * 2^{y_{N-1}}`), or `y_{N-1}` when `x_{N-1} == 0`
    ///   (Formula (12) would otherwise take `log2(0)`).
    #[inline]
    #[must_use]
    pub fn eval(&self, x: f32) -> f32 {
        let pts = &self.points;
        let first = pts[0];
        // Catch `x <= first.x` AND `NaN` without ever falling through to
        // `pts[1]` on a 1-point curve.
        if x.is_nan() || x <= first.x {
            return first.y;
        }
        let last = pts[pts.len() - 1];
        if x >= last.x {
            if x > last.x && last.x > 0.0 {
                return last.y + log2f(last.x / x);
            }
            return last.y;
        }
        // Binary search for segment [lo, lo + 1] with pts[lo].x <= x < pts[lo + 1].x.
        // Guaranteed `pts.len() >= 2` because `first.x < x < last.x`.
        let mut lo = 0usize;
        let mut hi = pts.len() - 1;
        while lo + 1 < hi {
            let mid = lo + (hi - lo) / 2;
            if pts[mid].x <= x {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let p0 = pts[lo];
        let p1 = pts[lo + 1];
        let h = p1.x - p0.x;
        if h <= 0.0 {
            return p0.y;
        }
        let t = (x - p0.x) / h;
        let m0 = h * p0.m;
        let m1 = h * p1.m;
        let c3 = 2.0 * p0.y + m0 - 2.0 * p1.y + m1;
        let c2 = -3.0 * p0.y + 3.0 * p1.y - 2.0 * m0 - m1;
        let c1 = m0;
        let c0 = p0.y;
        ((c3 * t + c2) * t + c1) * t + c0
    }
}

/// Shared normative validator for `GainCurve::new` and `GainCurve::from_pchip_points`.
fn validate_points(points: &[ControlPoint]) -> Result<(), At<Error>> {
    if points.is_empty() || points.len() > MAX_CONTROL_POINTS {
        return Err(at!(Error::InvalidControlPointCount(points.len())));
    }
    for (i, p) in points.iter().enumerate() {
        if !p.x.is_finite()
            || !(0.0..=MAX_CONTROL_POINT_X).contains(&p.x)
            || !p.y.is_finite()
            || !(-MAX_CONTROL_POINT_Y..=MAX_CONTROL_POINT_Y).contains(&p.y)
            || !p.m.is_finite()
        {
            return Err(at!(Error::InvalidControlPoint { index: i }));
        }
        if i > 0 {
            let prev = points[i - 1];
            if p.x < prev.x || (p.x == prev.x && p.y != prev.y) {
                return Err(at!(Error::NonMonotonicControlPoints));
            }
        }
    }
    Ok(())
}

/// SMPTE ST 2094-50 Clause C.3.9 (Formulas C.7–C.10) PCHIP slope computation.
fn populate_pchip_slopes(pts: &mut [ControlPoint]) {
    let n = pts.len();
    if n <= 1 {
        if n == 1 {
            pts[0].m = 0.0;
        }
        return;
    }
    let mut h = [0.0f32; MAX_CONTROL_POINTS];
    let mut s = [0.0f32; MAX_CONTROL_POINTS];
    for i in 0..n - 1 {
        h[i] = pts[i + 1].x - pts[i].x;
        s[i] = if h[i] != 0.0 {
            (pts[i + 1].y - pts[i].y) / h[i]
        } else {
            0.0
        };
    }

    let endpoint_slope = |h0: f32, h1: f32, s0: f32, s1: f32| -> f32 {
        let mut m = ((2.0 * h0 + h1) * s0 - h0 * s1) / (h0 + h1);
        if m.is_sign_negative() != s0.is_sign_negative() {
            m = 0.0;
        } else if m.is_sign_negative() != s1.is_sign_negative() && m.abs() > 3.0 * s0.abs() {
            m = 3.0 * s0;
        }
        m
    };

    for i in 0..n {
        if i > 0 && i + 1 < n && pts[i - 1].x < pts[i].x && pts[i].x < pts[i + 1].x {
            // Interior point (Formula C.8).
            if s[i - 1].is_sign_negative() != s[i].is_sign_negative()
                || (s[i - 1] == 0.0 && s[i] == 0.0)
            {
                pts[i].m = 0.0;
            } else {
                let num = 3.0 * (h[i - 1] + h[i]) * s[i - 1] * s[i];
                let den = (2.0 * h[i - 1] + h[i]) * s[i - 1] + (h[i - 1] + 2.0 * h[i]) * s[i];
                pts[i].m = if den != 0.0 { num / den } else { 0.0 };
            }
        } else if i + 1 < n && pts[i].x < pts[i + 1].x {
            // Left endpoint (Formula C.9).
            if i + 2 < n && pts[i + 1].x < pts[i + 2].x {
                pts[i].m = endpoint_slope(h[i], h[i + 1], s[i], s[i + 1]);
            } else {
                pts[i].m = s[i];
            }
        } else if i > 0 && pts[i - 1].x < pts[i].x {
            // Right endpoint (Formula C.10).
            if i >= 2 && pts[i - 2].x < pts[i - 1].x {
                pts[i].m = endpoint_slope(h[i - 1], h[i - 2], s[i - 1], s[i - 2]);
            } else {
                pts[i].m = s[i - 1];
            }
        } else {
            pts[i].m = 0.0;
        }
    }
}
