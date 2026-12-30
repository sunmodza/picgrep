class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.2.1"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.2.1/picgrep-aarch64-apple-darwin.tar.gz"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.2.1/picgrep-x86_64-apple-darwin.tar.gz"
    end
  end

  on_linux do
    url "https://github.com/sunmodza/picgrep/releases/download/v0.2.1/picgrep-x86_64-unknown-linux-gnu.tar.gz"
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
