import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
R_FOLDER = Path(__file__).parent.parent.joinpath("r")
RSCRIPT = "/Library/Frameworks/R.framework/Versions/4.6/Resources/bin/Rscript"



def run_r_script(weight: float, path: str, r_script: str = "main_pbpk_acat_mod.R"):
    r_script_path = R_FOLDER / r_script

    if not Path(r_script_path).exists():
        raise FileNotFoundError(f"R script not found: {r_script_path}")

    result = subprocess.run(
        [RSCRIPT, r_script_path, str(weight), path],
        capture_output=True, text=True,
        cwd=PROJECT_ROOT
    )

    # print for debugging
    if result.returncode != 0:
        raise RuntimeError(
            f"R script failed (code {result.returncode}):\n"
            f"STDOUT: {result.stdout}\n"
            f"STDERR: {result.stderr}"
        )
    return result.stdout

if __name__ == "__main__":

    weight = 85.0
    output_path = Path("output") / f"weight_{int(weight)}.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    run_r_script(
        weight=weight, path=str(output_path),
        r_script="main_pbpk_acat_mod.R"
    )
    print(f"Output written to: {output_path}")

    