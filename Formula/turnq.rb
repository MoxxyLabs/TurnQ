class Turnq < Formula
  desc "Terminal for local and cloud language models with LoRA routing, evals, and foundry"
  homepage "https://github.com/MoxxyLabs/TurnQ"
  version "0.1.0-alpha.3"
  license "MIT"

  head do
    url "https://github.com/MoxxyLabs/TurnQ.git", branch: "main"
    depends_on "rust" => :build
  end

  on_macos do
    on_arm do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/v0.1.0-alpha.3/turnq-v0.1.0-alpha.3-aarch64-apple-darwin.tar.gz"
      sha256 "e039e5d6dedf4b831aec06157795eb6c4f54752407e8abde1c31971d4b96b042"
    end
    on_intel do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/v0.1.0-alpha.3/turnq-v0.1.0-alpha.3-x86_64-apple-darwin.tar.gz"
      sha256 "076c6ee5ec22fe8def595382c979d9fa34e89a6aaabf97d4add1aadc69b2b3ae"
    end
  end

  on_linux do
    on_arm do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/v0.1.0-alpha.3/turnq-v0.1.0-alpha.3-aarch64-unknown-linux-gnu.tar.gz"
      sha256 "6f99a8f983aa463f35cd94a047dc77df83d0915d0365d7d14bf6fe7f7a6bd74a"
    end
    on_intel do
      url "https://github.com/MoxxyLabs/TurnQ/releases/download/v0.1.0-alpha.3/turnq-v0.1.0-alpha.3-x86_64-unknown-linux-gnu.tar.gz"
      sha256 "53156f1032639452f302087d9b06a6147a41691dc3dcaffadc556c25a34df83a"
    end
  end

  def install
    if build.head?
      system "cargo", "install", *std_cargo_args(path: "crates/turnq-cli")
    else
      bin.install "turnq"
    end
  end

  test do
    assert_match "turnq", shell_output("#{bin}/turnq --version")
  end
end
