class Picgrep < Formula
  desc "ripgrep for images — fast, pluggable Vision Grep CLI in Rust"
  homepage "https://sunmodza.github.io/picgrep/"
  version "0.3.3"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.3/picgrep-aarch64-apple-darwin.tar.gz"
      sha256 "1827b68eb74880622f80bd5648c8f1ac8d44e2c1f899daef54cc314832afd056"
    else
      url "https://github.com/sunmodza/picgrep/releases/download/v0.3.3/picgrep-x86_64-apple-darwin.tar.gz"
      sha256 "340ec1398be77dd192b53133cc89654e4528a1d087bd13ece42a4b3e29073ac2"
    end
  end

  on_linux do
    url "https://github.com/sunmodza/picgrep/releases/download/v0.3.3/picgrep-x86_64-unknown-linux-gnu.tar.gz"
    sha256 "f6206df1326376f6e615b6599bada3ae49c7447d60b9aa1a1545ab94cf3d6f58"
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
