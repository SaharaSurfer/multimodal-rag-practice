{pkgs, ...}: {
  # NixOS exposes the NVIDIA driver (libcuda) here; without it torch falls back to CPU.
  env.LD_LIBRARY_PATH = "/run/opengl-driver/lib";

  languages.python = {
    enable = true;
    package = pkgs.python312;

    poetry = {
      enable = true;
      package = pkgs.poetry;
      activate.enable = true;
      install.enable = true;
    };
  };

  git-hooks.hooks = {
    trim-trailing-whitespace.enable = true;
    end-of-file-fixer.enable = true;
    check-yaml.enable = true;

    ruff.enable = true;
    ruff-format.enable = true;
  };
}
