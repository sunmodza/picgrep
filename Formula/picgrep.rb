class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.3.5"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.5/picgrep-aarch64-apple-darwin.tar.gz"
      sha256 "c90bf9a04fc995b75c7e7bfa82bb94abe0523c3051f207a3b89e8dce03c17576"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.5/picgrep-x86_64-apple-darwin.tar.gz"
      sha256 "62fbf7aa0b4476a44af903e530a0961b3e3bdbebb44565b8133ea93320971ccb"
    end
  end

  on_linux do
    url "https://github.com/sunmodza/picgrep/releases/download/v0.3.5/picgrep-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "c1a3b203a18e7ffadc2fcbe5a6a701a2db9690b356f7e9cf48a955ba0b8e65cb"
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
