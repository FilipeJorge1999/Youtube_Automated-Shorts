# Kaggle GPU job: generate test clips with Wan2GP (free, open weights). Runs headless; clips land in /kaggle/working/out.
import json, subprocess, sys, time
run = lambda c: subprocess.run(c, shell=True, check=True)
run("nvidia-smi")
# model weights (~15 GB) go to /tmp so they do not count against the 20 GB output folder
run("git clone --depth 1 https://github.com/deepbeepmeep/Wan2GP /tmp/Wan2GP")
# keep Kaggle's CUDA torch: pin it so Wan2GP's requirements don't replace it
pins = subprocess.run("pip freeze | grep -E '^(torch|torchvision|torchaudio)=='", shell=True, capture_output=True, text=True).stdout
open("/kaggle/working/pins.txt", "w").write(pins)
run("pip install -q --no-cache-dir -c /kaggle/working/pins.txt -r /tmp/Wan2GP/requirements.txt")
prompts = [
    "A honeybee flying in slow motion over yellow flowers, macro shot, soft morning light, cinematic",
    "An empty supermarket aisle with bare shelves, flickering lights, slow camera push in, cinematic",
]
tasks = [{"model_type": "ti2v_2_2_fastwan", "prompt": p, "resolution": "704x1280", "video_length": 121,
          "num_inference_steps": 3, "guidance_scale": 1, "flow_shift": 3, "seed": 7} for p in prompts]
json.dump(tasks, open("/kaggle/working/tasks.json", "w"), indent=1)
t = time.time()
run("cd /tmp/Wan2GP && python wgp.py --process /kaggle/working/tasks.json --output-dir /kaggle/working/out --verbose 1")
print(f"generation took {time.time() - t:.0f}s")
run("ls -la /kaggle/working/out")
