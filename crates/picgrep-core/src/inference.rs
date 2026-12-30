use serde::{Deserialize, Serialize};

use crate::geometry::BoundingBox;

/// Object detection entry produced by a detector model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Detection {
    pub label: String,
    #[serde(rename = "box")]
    pub bbox: BoundingBox,
    pub conf: f32,
    #[serde(default)]
    pub attrs: Vec<String>,
}

/// Image-level scene or quality tag produced by a classifier, enricher, or open-vocab model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SceneTag {
    pub tag: String,
    pub conf: f32,
}

/// Text span produced by an OCR runner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrSpan {
    pub text: String,
    #[serde(rename = "box")]
    pub bbox: BoundingBox,
    pub conf: f32,
}

/// Standard inference output contract per `(image, package)`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InferenceOutput {
    #[serde(default)]
    pub detections: Vec<Detection>,
    #[serde(default)]
    pub scene_tags: Vec<SceneTag>,
    #[serde(default)]
    pub ocr_spans: Vec<OcrSpan>,
    /// Optional L2-normalized image embedding (e.g. 512-dim CLIP vector) persisted in SQLite WAL
    /// so subsequent open-vocabulary text queries re-score cached images with zero vision inference.
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
}

impl InferenceOutput {
    pub fn is_empty(&self) -> bool {
        self.detections.is_empty()
            && self.scene_tags.is_empty()
            && self.ocr_spans.is_empty()
            && self.embedding.is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inference_output_json_and_postcard_roundtrip() {
        let out = InferenceOutput {
            detections: vec![Detection {
                label: "cat".into(),
                bbox: BoundingBox::new(0.1, 0.2, 0.5, 0.8),
                conf: 0.91,
                attrs: vec!["orange".into()],
            }],
            scene_tags: vec![SceneTag {
                tag: "indoor".into(),
                conf: 0.88,
            }],
            ocr_spans: vec![OcrSpan {
                text: "Error 500".into(),
                bbox: BoundingBox::new(0.05, 0.05, 0.4, 0.12),
                conf: 0.95,
            }],
            embedding: None,
        };

        let json = serde_json::to_string(&out).unwrap();
        assert!(json.contains("\"box\":[0.1,0.2,0.5,0.8]"));
        let from_json: InferenceOutput = serde_json::from_str(&json).unwrap();
        assert_eq!(from_json, out);

        let bytes = postcard::to_allocvec(&out).unwrap();
        let from_bin: InferenceOutput = postcard::from_bytes(&bytes).unwrap();
        assert_eq!(from_bin, out);
    }
}
