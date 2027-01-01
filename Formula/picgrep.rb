class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.3.7"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.7/picgrep-aarch64-apple-darwin.tar.gz"
      sha256 "34bcfc1c3db04f65c91e258245f0afa5bcae32a47403a32947cf8a0899a70a6a"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.7/picgrep-x86_64-apple-darwin.tar.gz"
      sha256 "39b728052aa62564ad7043e00ae90a883ead6d166fbf8af1c77b3f7b5e258924"
    end
  end

  on_linux do
    depends_on arch: :x86_64
    url "https://github.com/sunmodza/picgrep/releases/download/v0.3.7/picgrep-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "d400cfe4a8769b7ceec0ba3227ecba00f2f5cd9cd4561072710031a5e1ff0dfd"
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
