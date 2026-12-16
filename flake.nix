{
  description = "Voice conversation CLI for headless Codex or Pi using AssemblyAI STT 3.7 Realtime Agent and Caramel-2 GPU TTS";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    caramel-2-linux = {
      url = "github:rksm/caramel-2-linux";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    {
      self,
      nixpkgs,
      caramel-2-linux,
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
      ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in
    {
      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
          pkgsCuda = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              nvidia.acceptLicense = true;
            };
          };

          mkAiTalk =
            {
              p,
              torchPkg,
              nameSuffix ? "",
            }:
            let
              pyEnv = p.python3.withPackages (ps: [
                torchPkg
                ps.safetensors
                ps.tokenizers
                ps.scipy
                ps.soundfile
                ps.numpy
                ps.huggingface-hub
                ps.websockets
              ]);
            in
            p.stdenv.mkDerivation {
              pname = "ai-talk${nameSuffix}";
              version = "0.1.0";
              src = self;

              nativeBuildInputs = [ p.makeWrapper ];

              installPhase = ''
                runHook preInstall
                mkdir -p $out/lib/ai-talk $out/bin
                cp -r src/ai_talk $out/lib/ai-talk/
                cp ${caramel-2-linux}/caramel.py $out/lib/ai-talk/

                makeWrapper ${pyEnv}/bin/python3 $out/bin/ai-talk \
                  --set PYTHONPATH "$out/lib/ai-talk" \
                  --set RUBBERBAND_LIB "${p.rubberband}/lib/librubberband.so.3" \
                  --add-flags "-m ai_talk" \
                  --prefix PATH : "${
                    p.lib.makeBinPath [
                      p.pulseaudio
                      p.pipewire
                      p.ffmpeg
                      p.curl
                    ]
                  }"

                mkdir -p $out/share/bash-completion/completions \
                  $out/share/zsh/site-functions \
                  $out/share/fish/vendor_completions.d
                for shell in bash zsh fish; do
                  PYTHONPATH="$out/lib/ai-talk" ${pyEnv}/bin/python3 -m ai_talk.completions "$shell" \
                    > $out/share/$(case "$shell" in
                      bash) echo bash-completion/completions/ai-talk ;;
                      zsh) echo zsh/site-functions/_ai-talk ;;
                      fish) echo fish/vendor_completions.d/ai-talk.fish ;;
                    esac)
                done
                runHook postInstall
              '';

              meta = with p.lib; {
                description = "Voice conversation CLI for headless Codex or Pi with AssemblyAI STT and Caramel-2 TTS";
                mainProgram = "ai-talk";
              };
            };

          cudaPkg = mkAiTalk {
            p = pkgsCuda;
            torchPkg = pkgsCuda.python3Packages.torchWithCuda;
            nameSuffix = "-cuda";
          };
          cpuPkg = mkAiTalk {
            p = pkgs;
            torchPkg = pkgs.python3Packages.torch;
            nameSuffix = "-cpu";
          };
        in
        {
          default = cudaPkg;
          ai-talk = cudaPkg;
          ai-talk-cuda = cudaPkg;
          ai-talk-cpu = cpuPkg;
        }
      );

      apps = forAllSystems (
        system:
        let
          pkgs = self.packages.${system};
        in
        {
          default = {
            type = "app";
            program = "${pkgs.ai-talk}/bin/ai-talk";
          };
          ai-talk = {
            type = "app";
            program = "${pkgs.ai-talk}/bin/ai-talk";
          };
          ai-talk-cpu = {
            type = "app";
            program = "${pkgs.ai-talk-cpu}/bin/ai-talk";
          };
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgsCuda = import nixpkgs {
            inherit system;
            config = {
              allowUnfree = true;
              cudaSupport = true;
              nvidia.acceptLicense = true;
            };
          };
          pyEnv = pkgsCuda.python3.withPackages (ps: [
            ps.torchWithCuda
            ps.safetensors
            ps.tokenizers
            ps.scipy
            ps.soundfile
            ps.numpy
            ps.huggingface-hub
            ps.websockets
            ps.pytest
            ps.pytest-asyncio
          ]);
        in
        {
          default = pkgsCuda.mkShell {
            packages = [
              pyEnv
              pkgsCuda.pulseaudio
              pkgsCuda.pipewire
              pkgsCuda.ffmpeg
            ];
            shellHook = ''
              export PYTHONPATH="$PWD/src:${caramel-2-linux}:$PYTHONPATH"
              export RUBBERBAND_LIB="${pkgsCuda.rubberband}/lib/librubberband.so.3"
            '';
          };
        }
      );
    };
}
