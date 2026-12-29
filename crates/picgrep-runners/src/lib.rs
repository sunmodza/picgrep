//! Tier-1 built-in & ONNX inference runners plus Tier-2 isolated JSON-RPC plugin runner.

pub use picgrep_core::InferenceOutput;

/// Supported hardware execution providers with automatic CPU fallback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionProvider {
    Cuda,
    CoreMl,
    DirectMl,
    Cpu,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_provider_variant_exists() {
        assert_eq!(ExecutionProvider::Cpu, ExecutionProvider::Cpu);
    }
}
