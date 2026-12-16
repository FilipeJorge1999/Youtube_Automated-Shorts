# Kaggle GPU job, launched by make.py for every episode: one Wan2GP clip per scene (free, open weights).
# make.py fills RUN and PROMPTS; clips land in /kaggle/working/clips/<RUN>_<i>.mp4.
import glob, json, os, re, subprocess
RUN = "RUN_ID"
PROMPTS = []
run = lambda c: subprocess.run(c, shell=True, check=True)
run("nvidia-smi")
run("git clone --depth 1 https://github.com/deepbeepmeep/Wan2GP /tmp/Wan2GP")  # weights go to /tmp, not the 20 GB output folder
# keep Kaggle's CUDA torch: pin it so Wan2GP's requirements don't replace it
pins = subprocess.run("pip freeze | grep -E '^(torch|torchvision|torchaudio)=='", shell=True, capture_output=True, text=True).stdout
open("/tmp/pins.txt", "w").write(pins)
run("pip install -q --no-cache-dir -c /tmp/pins.txt -r /tmp/Wan2GP/requirements.txt")
tasks = [{"model_type": "ti2v_2_2_fastwan", "prompt": p, "resolution": "704x1280", "video_length": 97,
          "num_inference_steps": 3, "guidance_scale": 1, "flow_shift": 3, "seed": 7} for p in PROMPTS]
json.dump(tasks, open("/tmp/tasks.json", "w"))
# one failed clip must not lose the others: Wan2GP keeps going and exits 1, we still collect what was saved
subprocess.run("cd /tmp/Wan2GP && python wgp.py --process /tmp/tasks.json --output-dir /tmp/out --verbose 1", shell=True)
os.makedirs("/kaggle/working/clips", exist_ok=True)
norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())
for f in glob.glob("/tmp/out/*.mp4"):
    for i, p in enumerate(PROMPTS):  # Wan2GP names files after the prompt
        if norm(p)[:40] in norm(os.path.basename(f)):
            os.replace(f, f"/kaggle/working/clips/{RUN}_{i}.mp4")
            break
print(sorted(os.listdir("/kaggle/working/clips")))
