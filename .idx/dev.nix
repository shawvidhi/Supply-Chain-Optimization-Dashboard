{ pkgs, ... }: {
  channel = "stable-24.05";
  packages = [
    pkgs.python3
    pkgs.pip
  ];
  idx = {
    extensions = [
      "ms-python.python"
    ];
    workspace = {
      onCreate = {
        pip-install = "pip install -r requirements.txt";
      };
    };
  };
}
