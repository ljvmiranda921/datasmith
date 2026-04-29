# Experiments

To run experiments locally, simply call the bash script directly from the `jobs/` directory:

```bash
bash jobs/<job_script> [args...]
```

We also provide submission scripts for certain clusters such as [Cambridge Service for Data Driven Discovery (CSD3) cluster](https://docs.hpc.cam.ac.uk/hpc/index.html) and the [Isambard-AI](https://docs.isambard.ac.uk/) Cluster.
These wrappers handle cluster-specific setup like module loading and cache configuration:

```bash
# Wilkes-CSD3
sbatch [--array=...] slurm_submit.wilkes-csd3 jobs/<job_script> [args...]

# Isambard AI Cluster
sbatch [--array=...] slurm_submit.isambard jobs/<job_script> [args...]
```

## Serving a vLLM server on Isambard

```sh
sbatch experiments/isambard_serve_vllm_single.sh
```