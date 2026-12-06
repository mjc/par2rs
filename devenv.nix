{
  lib,
  pkgs,
  ...
}: {
  languages.rust = {
    enable = true;
    channel = "stable";
    components = [
      "rustc"
      "cargo"
      "clippy"
      "rustfmt"
      "rust-src"
      "rust-analyzer"
      "llvm-tools-preview"
    ];
  };

  packages =
    (with pkgs; [
      cargo-nextest
      git
      openssl
      par2cmdline-turbo
      pkg-config
      python3
    ])
    ++ lib.optionals pkgs.stdenv.hostPlatform.isLinux (with pkgs; [
      heaptrack
      perf
      valgrind
    ]);
}
