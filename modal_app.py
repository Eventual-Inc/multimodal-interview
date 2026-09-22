"""Run baseline.py on Modal against the dataset volume. Copy this to run your own code.

  modal run modal_app.py
"""

import modal

app = modal.App("multimodal-interview")
data = modal.Volume.from_name("reassemble").read_only()
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("numpy", "h5py", "scikit-learn")
    .add_local_file("spans_data.json", "/root/spans_data.json")
    .add_local_python_source("baseline", "scoring")
)


@app.function(image=image, volumes={"/data": data}, cpu=16, memory=32768, timeout=3600)
def run_baseline() -> str:
    import baseline

    baseline.main(["--data", "/data", "--gt", "/root/spans_data.json", "--out", "/tmp/predictions.json"])
    return open("/tmp/predictions.json").read()


@app.local_entrypoint()
def main():
    with open("predictions.json", "w") as f:
        f.write(run_baseline.remote())
    print("wrote predictions.json")
