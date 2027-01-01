class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.3.6"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.6/picgrep-aarch64-apple-darwin.tar.gz"
      sha256 "ab14680aa42fbd2b7994314d679c6049352aadb3020e94381bb225f1f4a3e4dd"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.6/picgrep-x86_64-apple-darwin.tar.gz"
      sha256 "e6d1b02e9b273f4379943bde846583fae71d1667703ff77a900bcca1a5152fd5"
    end
  end

  on_linux do
    depends_on arch: :x86_64
    url "https://github.com/sunmodza/picgrep/releases/download/v0.3.6/picgrep-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "107e4b9bb8c1e916950ceaf75cb322772be7115f3789ddf91b7ff284e1e5b5fd"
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
