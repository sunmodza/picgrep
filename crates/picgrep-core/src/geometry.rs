use std::fmt;

use serde::{Deserialize, Serialize};

const EPS: f32 = 1e-6;

/// A box whose bottom edge is at or below this line is treated as cut off by the bottom of the photo.
/// Detectors often stop a few pixels short of the real edge, so this is slightly less than `1.0`.
const CUT_OFF_BOTTOM: f32 = 0.98;

/// Normalized bounding box in `[0.0, 1.0]` image coordinates (`[x1, y1, x2, y2]`).
/// Origin `(0.0, 0.0)` is at the top-left corner of the image.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(from = "[f32; 4]", into = "[f32; 4]")]
pub struct BoundingBox {
    pub x1: f32,
    pub y1: f32,
    pub x2: f32,
    pub y2: f32,
}

impl From<[f32; 4]> for BoundingBox {
    fn from([x1, y1, x2, y2]: [f32; 4]) -> Self {
        Self::new(x1, y1, x2, y2)
    }
}

impl From<BoundingBox> for [f32; 4] {
    fn from(b: BoundingBox) -> Self {
        [b.x1, b.y1, b.x2, b.y2]
    }
}

/// Spatial relationship between two object detections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpatialRelation {
    On,
    In,
    Inside,
    Near,
    LeftOf,
    RightOf,
    Above,
    Below,
}

impl SpatialRelation {
    pub const ALL: &'static [SpatialRelation] = &[
        SpatialRelation::On,
        SpatialRelation::In,
        SpatialRelation::Inside,
        SpatialRelation::Near,
        SpatialRelation::LeftOf,
        SpatialRelation::RightOf,
        SpatialRelation::Above,
        SpatialRelation::Below,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::On => "on",
            Self::In => "in",
            Self::Inside => "inside",
            Self::Near => "near",
            Self::LeftOf => "left-of",
            Self::RightOf => "right-of",
            Self::Above => "above",
            Self::Below => "below",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "on" => Some(Self::On),
            "in" => Some(Self::In),
            "inside" => Some(Self::Inside),
            "near" => Some(Self::Near),
            "left-of" => Some(Self::LeftOf),
            "right-of" => Some(Self::RightOf),
            "above" => Some(Self::Above),
            "below" => Some(Self::Below),
            _ => None,
        }
    }
}

impl fmt::Display for SpatialRelation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Frame region anchor (`@region`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum FrameAnchor {
    Top,
    Bottom,
    Left,
    Right,
    Center,
    TopLeft,
    TopRight,
    BottomLeft,
    BottomRight,
}

impl FrameAnchor {
    pub const ALL: &'static [FrameAnchor] = &[
        FrameAnchor::Top,
        FrameAnchor::Bottom,
        FrameAnchor::Left,
        FrameAnchor::Right,
        FrameAnchor::Center,
        FrameAnchor::TopLeft,
        FrameAnchor::TopRight,
        FrameAnchor::BottomLeft,
        FrameAnchor::BottomRight,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Top => "top",
            Self::Bottom => "bottom",
            Self::Left => "left",
            Self::Right => "right",
            Self::Center => "center",
            Self::TopLeft => "top-left",
            Self::TopRight => "top-right",
            Self::BottomLeft => "bottom-left",
            Self::BottomRight => "bottom-right",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "top" => Some(Self::Top),
            "bottom" => Some(Self::Bottom),
            "left" => Some(Self::Left),
            "right" => Some(Self::Right),
            "center" => Some(Self::Center),
            "top-left" => Some(Self::TopLeft),
            "top-right" => Some(Self::TopRight),
            "bottom-left" => Some(Self::BottomLeft),
            "bottom-right" => Some(Self::BottomRight),
            _ => None,
        }
    }
}

impl fmt::Display for FrameAnchor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "@{}", self.as_str())
    }
}

impl BoundingBox {
    /// Creates a normalized bounding box, clamping coordinates into `[0.0, 1.0]`
    /// and ensuring `x1 <= x2` and `y1 <= y2`.
    pub fn new(x1: f32, y1: f32, x2: f32, y2: f32) -> Self {
        let x1 = if x1.is_nan() { 0.0 } else { x1 };
        let y1 = if y1.is_nan() { 0.0 } else { y1 };
        let x2 = if x2.is_nan() { 0.0 } else { x2 };
        let y2 = if y2.is_nan() { 0.0 } else { y2 };
        let (x1, x2) = if x1 <= x2 { (x1, x2) } else { (x2, x1) };
        let (y1, y2) = if y1 <= y2 { (y1, y2) } else { (y2, y1) };
        Self {
            x1: x1.clamp(0.0, 1.0),
            y1: y1.clamp(0.0, 1.0),
            x2: x2.clamp(0.0, 1.0),
            y2: y2.clamp(0.0, 1.0),
        }
    }

    pub fn width(&self) -> f32 {
        (self.x2 - self.x1).max(0.0)
    }

    pub fn height(&self) -> f32 {
        (self.y2 - self.y1).max(0.0)
    }

    pub fn area(&self) -> f32 {
        self.width() * self.height()
    }

    pub fn center(&self) -> (f32, f32) {
        ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)
    }

    pub fn horizontal_overlap(&self, other: &Self) -> f32 {
        (self.x2.min(other.x2) - self.x1.max(other.x1)).max(0.0)
    }

    pub fn vertical_overlap(&self, other: &Self) -> f32 {
        (self.y2.min(other.y2) - self.y1.max(other.y1)).max(0.0)
    }

    pub fn intersection_area(&self, other: &Self) -> f32 {
        self.horizontal_overlap(other) * self.vertical_overlap(other)
    }

    pub fn iou(&self, other: &Self) -> f32 {
        let inter = self.intersection_area(other);
        let union = self.area() + other.area() - inter;
        if union <= EPS {
            0.0
        } else {
            inter / union
        }
    }

    /// Fraction of `self`'s area contained inside `container`.
    pub fn containment_ratio(&self, container: &Self) -> f32 {
        let area = self.area();
        if area <= EPS {
            return 0.0;
        }
        self.intersection_area(container) / area
    }

    /// Minimum Euclidean edge-to-edge distance between two boxes (`0.0` if overlapping or touching).
    pub fn edge_distance(&self, other: &Self) -> f32 {
        let dx = if self.x2 < other.x1 {
            other.x1 - self.x2
        } else if other.x2 < self.x1 {
            self.x1 - other.x2
        } else {
            0.0
        };
        let dy = if self.y2 < other.y1 {
            other.y1 - self.y2
        } else if other.y2 < self.y1 {
            self.y1 - other.y2
        } else {
            0.0
        };
        (dx * dx + dy * dy).sqrt()
    }

    /// Deterministic spatial relationship check (`self <rel> other`).
    pub fn matches_relation(&self, rel: SpatialRelation, other: &Self) -> bool {
        let (cx_a, cy_a) = self.center();
        let (cx_b, cy_b) = other.center();
        let w_a = self.width();
        let h_a = self.height();
        let w_b = other.width();
        let h_b = other.height();

        match rel {
            SpatialRelation::In | SpatialRelation::Inside => self.containment_ratio(other) >= 0.75,
            SpatialRelation::On => {
                let horiz_ratio = self.horizontal_overlap(other) / w_a.max(EPS);
                let top_surface_contact = horiz_ratio >= 0.25
                    && cy_a < cy_b
                    && self.y2 >= (other.y1 - 0.15 * h_b)
                    && self.y2 <= other.y2 + EPS;
                // Real 2D photos of sofas/beds/chairs have backrests extending above the seat cushion,
                // so a smaller object resting on the cushion lies inside the larger box above its floor edge.
                // That floor edge is out of view when the photo cuts the furniture off at the bottom (close-ups),
                // so there is nothing to measure the 5% margin from.
                let above_floor_edge =
                    other.y2 >= CUT_OFF_BOTTOM - EPS || self.y2 <= other.y2 - 0.05 * h_b + EPS;
                let seated_on_furniture = self.area() < other.area() * 0.75
                    && self.containment_ratio(other) >= 0.70
                    && above_floor_edge;
                top_surface_contact || seated_on_furniture
            }
            SpatialRelation::Above => {
                let aligned = self.horizontal_overlap(other) > 0.0
                    || (cx_a - cx_b).abs() <= 0.5 * (w_a + w_b);
                // Either box may pass, so a photo and its mirror image give mirrored answers even
                // when one box is much larger.
                let clear = self.y2 <= cy_b + EPS || other.y1 >= cy_a - EPS;
                cy_a < cy_b && aligned && clear
            }
            SpatialRelation::Below => other.matches_relation(SpatialRelation::Above, self),
            SpatialRelation::LeftOf => {
                let aligned =
                    self.vertical_overlap(other) > 0.0 || (cy_a - cy_b).abs() <= 0.5 * (h_a + h_b);
                let clear =
                    self.x2 <= cx_b + 0.15 * w_b + EPS || other.x1 >= cx_a - 0.15 * w_a - EPS;
                cx_a < cx_b && aligned && clear
            }
            SpatialRelation::RightOf => other.matches_relation(SpatialRelation::LeftOf, self),
            SpatialRelation::Near => self.edge_distance(other) <= 0.15 + EPS,
        }
    }

    /// Deterministic frame anchor region check using the box center `(cx, cy)`.
    pub fn matches_anchor(&self, anchor: FrameAnchor) -> bool {
        let (cx, cy) = self.center();
        match anchor {
            FrameAnchor::Top => cy <= 0.35 + EPS,
            FrameAnchor::Bottom => cy >= 0.65 - EPS,
            FrameAnchor::Left => cx <= 0.35 + EPS,
            FrameAnchor::Right => cx >= 0.65 - EPS,
            FrameAnchor::Center => {
                (0.25 - EPS..=0.75 + EPS).contains(&cx) && (0.25 - EPS..=0.75 + EPS).contains(&cy)
            }
            FrameAnchor::TopLeft => cx <= 0.40 + EPS && cy <= 0.40 + EPS,
            FrameAnchor::TopRight => cx >= 0.60 - EPS && cy <= 0.40 + EPS,
            FrameAnchor::BottomLeft => cx <= 0.40 + EPS && cy >= 0.60 - EPS,
            FrameAnchor::BottomRight => cx >= 0.60 - EPS && cy >= 0.60 - EPS,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_orders_and_handles_nan() {
        let b = BoundingBox::new(1.5, 0.8, -0.2, 0.2);
        assert_eq!(
            b,
            BoundingBox {
                x1: 0.0,
                y1: 0.2,
                x2: 1.0,
                y2: 0.8
            }
        );
        assert!((b.area() - 0.6).abs() < 1e-6);

        let nan_box = BoundingBox::new(f32::NAN, 0.1, 0.5, 0.5);
        assert_eq!(nan_box.x1, 0.0);
    }

    #[test]
    fn iou_and_containment() {
        let outer = BoundingBox::new(0.1, 0.1, 0.9, 0.9);
        let inner = BoundingBox::new(0.2, 0.2, 0.5, 0.5);
        assert!((inner.containment_ratio(&outer) - 1.0).abs() < 1e-6);
        assert!(inner.matches_relation(SpatialRelation::In, &outer));
        assert!(inner.matches_relation(SpatialRelation::Inside, &outer));
        assert!(!outer.matches_relation(SpatialRelation::Inside, &inner));

        let same = BoundingBox::new(0.2, 0.2, 0.5, 0.5);
        assert!((inner.iou(&same) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn spatial_on_relation() {
        let sofa = BoundingBox::new(0.1, 0.5, 0.9, 0.9);
        let cat = BoundingBox::new(0.3, 0.3, 0.5, 0.55);
        assert!(cat.matches_relation(SpatialRelation::On, &sofa));
        assert!(!sofa.matches_relation(SpatialRelation::On, &cat));

        // Real 2D sofa with tall backrest: cat seated on the cushion lies inside the sofa box
        let tall_sofa = BoundingBox::new(0.0, 0.08, 0.99, 0.98);
        let cushion_cat = BoundingBox::new(0.58, 0.39, 0.97, 0.68);
        assert!(cushion_cat.matches_relation(SpatialRelation::On, &tall_sofa));
        assert!(!tall_sofa.matches_relation(SpatialRelation::On, &cushion_cat));

        // Floating way above sofa is NOT "on" sofa
        let bird = BoundingBox::new(0.3, 0.05, 0.5, 0.15);
        assert!(!bird.matches_relation(SpatialRelation::On, &sofa));
        assert!(bird.matches_relation(SpatialRelation::Above, &sofa));
        assert!(sofa.matches_relation(SpatialRelation::Below, &bird));
    }

    #[test]
    fn spatial_on_furniture_cut_off_by_the_photo() {
        // Real boxes from COCO val2017 000000039769: two cats on a sofa that runs past the bottom of the photo.
        let sofa = BoundingBox::new(0.0, 0.004, 0.994, 0.996);
        let left_cat = BoundingBox::new(0.007, 0.114, 0.497, 0.981);
        let right_cat = BoundingBox::new(0.533, 0.053, 0.994, 0.777);
        assert!(left_cat.matches_relation(SpatialRelation::On, &sofa));
        assert!(right_cat.matches_relation(SpatialRelation::On, &sofa));
        assert!(!sofa.matches_relation(SpatialRelation::On, &left_cat));

        // The same cat reaching the floor edge of a sofa that is fully in view is in front of it, not on it.
        let whole_sofa = BoundingBox::new(0.0, 0.004, 0.994, 0.97);
        let floor_cat = BoundingBox::new(0.007, 0.114, 0.497, 0.96);
        assert!(!floor_cat.matches_relation(SpatialRelation::On, &whole_sofa));

        // A cut-off sofa still needs the cat to be mostly inside its box and clearly smaller than it.
        let beside = BoundingBox::new(0.5, 0.5, 0.9, 0.99);
        let narrow_sofa = BoundingBox::new(0.0, 0.3, 0.7, 1.0);
        assert!(!beside.matches_relation(SpatialRelation::On, &narrow_sofa));
        let huge_cat = BoundingBox::new(0.05, 0.1, 0.95, 1.0);
        assert!(!huge_cat.matches_relation(SpatialRelation::On, &sofa));
    }

    #[test]
    fn spatial_left_right_and_near() {
        let mug = BoundingBox::new(0.1, 0.4, 0.25, 0.6);
        let laptop = BoundingBox::new(0.3, 0.35, 0.7, 0.65);
        assert!(mug.matches_relation(SpatialRelation::LeftOf, &laptop));
        assert!(laptop.matches_relation(SpatialRelation::RightOf, &mug));
        assert!(mug.matches_relation(SpatialRelation::Near, &laptop));

        let far = BoundingBox::new(0.85, 0.85, 0.95, 0.95);
        assert!(!mug.matches_relation(SpatialRelation::Near, &far));
    }

    #[test]
    fn directions_are_mirror_symmetric() {
        use SpatialRelation::{Above, Below, LeftOf, RightOf};

        // Multiples of 1/16 are exact in f32, so mirroring them does not round.
        let spans: Vec<(f32, f32)> = (0..16)
            .step_by(3)
            .flat_map(|a| (a + 1..=16).step_by(2).map(move |b| (a, b)))
            .map(|(a, b)| (a as f32 / 16.0, b as f32 / 16.0))
            .collect();
        let mirror_x = |b: BoundingBox| BoundingBox::new(1.0 - b.x2, b.y1, 1.0 - b.x1, b.y2);
        let mirror_y = |b: BoundingBox| BoundingBox::new(b.x1, 1.0 - b.y2, b.x2, 1.0 - b.y1);
        for &(a1, a2) in &spans {
            for &(b1, b2) in &spans {
                for (c1, c2) in [(0.25, 0.5), (0.625, 0.75)] {
                    let a = BoundingBox::new(a1, 0.25, a2, 0.5);
                    let b = BoundingBox::new(b1, c1, b2, c2);
                    let left = a.matches_relation(LeftOf, &b);
                    assert_eq!(left, b.matches_relation(RightOf, &a), "{a:?} {b:?}");
                    let mirrored = mirror_x(a).matches_relation(RightOf, &mirror_x(b));
                    assert_eq!(left, mirrored, "{a:?} {b:?}");

                    let a = BoundingBox::new(0.25, a1, 0.5, a2);
                    let b = BoundingBox::new(c1, b1, c2, b2);
                    let above = a.matches_relation(Above, &b);
                    assert_eq!(above, b.matches_relation(Below, &a), "{a:?} {b:?}");
                    let mirrored = mirror_y(a).matches_relation(Below, &mirror_y(b));
                    assert_eq!(above, mirrored, "{a:?} {b:?}");
                }
            }
        }

        // A small object on the right part of a large one.
        let bed = BoundingBox::new(0.0, 0.3, 1.0, 1.0);
        let cat = BoundingBox::new(0.6, 0.4, 0.8, 0.6);
        assert!(cat.matches_relation(RightOf, &bed));
        assert!(!cat.matches_relation(LeftOf, &bed));
    }

    /// Each row has a pair just inside and a pair just outside one limit in docs/ARCHITECTURE.md.
    #[test]
    fn relation_limits_match_the_architecture_doc() {
        use SpatialRelation::{Above, In, LeftOf, Near, On};

        type Pair = ([f32; 4], [f32; 4]);
        #[rustfmt::skip]
        let rows: [(&str, SpatialRelation, Pair, Pair); 15] = [
            ("in: 75% contained", In,
                ([0.08, 0.4, 0.58, 0.6], [0.2, 0.0, 1.0, 1.0]),
                ([0.07, 0.4, 0.57, 0.6], [0.2, 0.0, 1.0, 1.0])),
            ("near: 0.15", Near,
                ([0.1, 0.4, 0.3, 0.6], [0.449, 0.4, 0.9, 0.6]),
                ([0.1, 0.4, 0.3, 0.6], [0.452, 0.4, 0.9, 0.6])),
            ("on: gap of 15% of B", On,
                ([0.3, 0.2, 0.5, 0.442], [0.1, 0.5, 0.9, 0.9]),
                ([0.3, 0.2, 0.5, 0.438], [0.1, 0.5, 0.9, 0.9])),
            ("on: not below B", On,
                ([0.3, 0.2, 0.5, 0.898], [0.1, 0.5, 0.9, 0.9]),
                ([0.3, 0.2, 0.5, 0.902], [0.1, 0.5, 0.9, 0.9])),
            ("on: 25% of the width", On,
                ([0.152, 0.3, 0.352, 0.55], [0.3, 0.5, 0.9, 0.9]),
                ([0.148, 0.3, 0.348, 0.55], [0.3, 0.5, 0.9, 0.9])),
            // The seated rows keep A's centre below B's, so that the contact rule cannot match.
            ("seated: 70% contained", On,
                ([0.458, 0.6, 0.658, 0.8], [0.0, 0.1, 0.6, 0.9]),
                ([0.462, 0.6, 0.662, 0.8], [0.0, 0.1, 0.6, 0.9])),
            ("seated: 75% of the area", On,
                ([0.0, 0.06, 0.85, 0.85], [0.0, 0.0, 1.0, 0.9]),
                ([0.0, 0.06, 0.86, 0.85], [0.0, 0.0, 1.0, 0.9])),
            ("seated: 5% above the floor edge", On,
                ([0.3, 0.5, 0.5, 0.858], [0.0, 0.1, 1.0, 0.9]),
                ([0.3, 0.5, 0.5, 0.862], [0.0, 0.1, 1.0, 0.9])),
            ("seated: cut off at 0.98", On,
                ([0.3, 0.5, 0.6, 0.975], [0.0, 0.1, 1.0, 0.98]),
                ([0.3, 0.5, 0.6, 0.97], [0.0, 0.1, 1.0, 0.975])),
            ("left-of: end of A", LeftOf,
                ([0.3, 0.4, 0.588, 0.6], [0.2, 0.4, 0.8, 0.6]),
                ([0.3, 0.4, 0.592, 0.6], [0.2, 0.4, 0.8, 0.6])),
            ("left-of: start of B", LeftOf,
                ([0.2, 0.4, 0.8, 0.6], [0.412, 0.4, 0.7, 0.6]),
                ([0.2, 0.4, 0.8, 0.6], [0.408, 0.4, 0.7, 0.6])),
            ("left-of: aligned", LeftOf,
                ([0.1, 0.1, 0.2, 0.3], [0.5, 0.298, 0.7, 0.5]),
                ([0.1, 0.1, 0.2, 0.3], [0.5, 0.302, 0.7, 0.5])),
            ("above: end of A", Above,
                ([0.4, 0.1, 0.6, 0.498], [0.4, 0.2, 0.6, 0.8]),
                ([0.4, 0.1, 0.6, 0.502], [0.4, 0.2, 0.6, 0.8])),
            ("above: start of B", Above,
                ([0.4, 0.2, 0.6, 0.8], [0.4, 0.502, 0.6, 0.7]),
                ([0.4, 0.2, 0.6, 0.8], [0.4, 0.498, 0.6, 0.7])),
            ("above: aligned", Above,
                ([0.1, 0.1, 0.3, 0.2], [0.298, 0.5, 0.5, 0.7]),
                ([0.1, 0.1, 0.3, 0.2], [0.302, 0.5, 0.5, 0.7])),
        ];
        for (limit, rel, inside, outside) in rows {
            for ((a, b), expected) in [(inside, true), (outside, false)] {
                let (a, b) = (BoundingBox::from(a), BoundingBox::from(b));
                assert_eq!(a.matches_relation(rel, &b), expected, "{limit}");
            }
        }
    }

    #[test]
    fn anchor_limits_match_the_architecture_doc() {
        use FrameAnchor::*;

        type Point = (f32, f32);
        let at = |cx: f32, cy: f32, anchor| {
            BoundingBox::new(cx - 0.05, cy - 0.05, cx + 0.05, cy + 0.05).matches_anchor(anchor)
        };
        #[rustfmt::skip]
        let rows: [(FrameAnchor, Point, Point); 16] = [
            (Top, (0.5, 0.348), (0.5, 0.352)),
            (Bottom, (0.5, 0.652), (0.5, 0.648)),
            (Left, (0.348, 0.5), (0.352, 0.5)),
            (Right, (0.652, 0.5), (0.648, 0.5)),
            (Center, (0.252, 0.5), (0.248, 0.5)),
            (Center, (0.748, 0.5), (0.752, 0.5)),
            (Center, (0.5, 0.252), (0.5, 0.248)),
            (Center, (0.5, 0.748), (0.5, 0.752)),
            (TopLeft, (0.398, 0.2), (0.402, 0.2)),
            (TopLeft, (0.2, 0.398), (0.2, 0.402)),
            (TopRight, (0.602, 0.2), (0.598, 0.2)),
            (TopRight, (0.8, 0.398), (0.8, 0.402)),
            (BottomLeft, (0.398, 0.8), (0.402, 0.8)),
            (BottomLeft, (0.2, 0.602), (0.2, 0.598)),
            (BottomRight, (0.602, 0.8), (0.598, 0.8)),
            (BottomRight, (0.8, 0.602), (0.8, 0.598)),
        ];
        for (anchor, inside, outside) in rows {
            assert!(at(inside.0, inside.1, anchor), "{anchor} {inside:?}");
            assert!(!at(outside.0, outside.1, anchor), "{anchor} {outside:?}");
        }
    }

    #[test]
    fn all_nine_frame_anchors() {
        let top = BoundingBox::new(0.4, 0.05, 0.6, 0.25);
        assert!(top.matches_anchor(FrameAnchor::Top));
        assert!(!top.matches_anchor(FrameAnchor::Bottom));

        let bottom = BoundingBox::new(0.4, 0.75, 0.6, 0.95);
        assert!(bottom.matches_anchor(FrameAnchor::Bottom));

        let left = BoundingBox::new(0.05, 0.4, 0.25, 0.6);
        assert!(left.matches_anchor(FrameAnchor::Left));

        let right = BoundingBox::new(0.75, 0.4, 0.95, 0.6);
        assert!(right.matches_anchor(FrameAnchor::Right));

        let center = BoundingBox::new(0.4, 0.4, 0.6, 0.6);
        assert!(center.matches_anchor(FrameAnchor::Center));

        let tl = BoundingBox::new(0.05, 0.05, 0.2, 0.2);
        assert!(tl.matches_anchor(FrameAnchor::TopLeft));

        let tr = BoundingBox::new(0.8, 0.05, 0.95, 0.2);
        assert!(tr.matches_anchor(FrameAnchor::TopRight));

        let bl = BoundingBox::new(0.05, 0.8, 0.2, 0.95);
        assert!(bl.matches_anchor(FrameAnchor::BottomLeft));

        let br = BoundingBox::new(0.8, 0.8, 0.95, 0.95);
        assert!(br.matches_anchor(FrameAnchor::BottomRight));
    }

    #[test]
    fn serde_json_array_format() {
        let b = BoundingBox::new(0.1, 0.2, 0.5, 0.8);
        let json = serde_json::to_string(&b).unwrap();
        assert_eq!(json, "[0.1,0.2,0.5,0.8]");
        let parsed: BoundingBox = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, b);
    }

    #[test]
    fn parse_and_display_roundtrip() {
        for rel in SpatialRelation::ALL {
            assert_eq!(SpatialRelation::parse(rel.as_str()), Some(*rel));
            assert_eq!(rel.to_string(), rel.as_str());
        }
        for anchor in FrameAnchor::ALL {
            assert_eq!(FrameAnchor::parse(anchor.as_str()), Some(*anchor));
            assert_eq!(anchor.to_string(), format!("@{}", anchor.as_str()));
        }
    }
}
