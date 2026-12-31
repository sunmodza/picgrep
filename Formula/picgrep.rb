class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.3.4"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.4/picgrep-aarch64-apple-darwin.tar.gz"
      sha256 "9dfc4e9f6b6935d0eccb9e4e4b3f062284de40b2603131cdefe6c2393bc74368"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.4/picgrep-x86_64-apple-darwin.tar.gz"
      sha256 "f6e629de46abc7a970dd50a3ea2136eb5907faf29b083ea8aff1ce6dc668eaf8"
    end
  end

  on_linux do
    url "https://github.com/sunmodza/picgrep/releases/download/v0.3.4/picgrep-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "a74f8911f2c7d8dc2cfeb8b68408cbd2942659b1ed708a8013d22609eba7471e"
  end

  def install
    bin.install "picgrep"
    # Install bundled ONNX Runtime library next to binary so `picgrep` finds it automatically
    Dir["libonnxruntime*"].each { |lib| bin.install lib }
  end

  test do
    assert_match "picgrep", shell_output("#{bin}/picgrep --version")
  end
end
