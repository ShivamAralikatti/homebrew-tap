class Easygit < Formula
  desc "Focused terminal UI for everyday Git and GitHub work"
  homepage "https://github.com/ShivamAralikatti/easygit"
  version "0.1.0"
  license "MIT"

  on_macos do
    if Hardware::CPU.arm?
      url "https://github.com/ShivamAralikatti/easygit/releases/download/v0.1.0/easygit_0.1.0_darwin_arm64.tar.gz"
      sha256 "fc72c56129e1370e3a320024289e75d04ce65ce027c09cb5a82caa59d113e4ec"
    else
      url "https://github.com/ShivamAralikatti/easygit/releases/download/v0.1.0/easygit_0.1.0_darwin_amd64.tar.gz"
      sha256 "9ae8e601479f1b9a1bd3cb46e6a94b4b553fcb1442887d449a1b34180279acec"
    end
  end

  on_linux do
    if Hardware::CPU.arm?
      url "https://github.com/ShivamAralikatti/easygit/releases/download/v0.1.0/easygit_0.1.0_linux_arm64.tar.gz"
      sha256 "5a475e252accc7f5f37753c01c11014d943b5ababad750c31c2224bd5e814fc1"
    else
      url "https://github.com/ShivamAralikatti/easygit/releases/download/v0.1.0/easygit_0.1.0_linux_amd64.tar.gz"
      sha256 "32ade6466e397ac1cec459b5469c3457d6ba718e925125c9a6547f0314dbd3ca"
    end
  end

  depends_on "git"
  depends_on "gh"

  def install
    bin.install "easygit"
    man1.install "man/easygit.1"
    bash_completion.install "completions/easygit.bash" => "easygit"
    zsh_completion.install "completions/_easygit"
    fish_completion.install "completions/easygit.fish"
  end

  test do
    assert_match "easygit 0.1.0", shell_output("#{bin}/easygit version")
  end
end
