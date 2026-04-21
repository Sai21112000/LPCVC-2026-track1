"""Share compiled models with the LPCVC evaluation team.

Required before submitting via lpcv.ai. The evaluation account
(lowpowervision@gmail.com) needs read access to both compile jobs so it
can pull the compiled DLCs and re-run inference on the held-out test set.
"""

import qai_hub

EVAL_EMAIL = "lowpowervision@gmail.com"

COMPILE_JOBS = {
    "image_encoder": "jpx7qd48g",
    "text_encoder": "j5mw7dm7p",
}


def share_job(job_id: str, email: str) -> None:
    job = qai_hub.get_job(job_id)
    job.modify_sharing(add_emails=[email])
    print(f"  shared {job_id} ({type(job).__name__}) with {email}")


def main() -> None:
    print(f"Sharing {len(COMPILE_JOBS)} compile job(s) with {EVAL_EMAIL}...")
    for label, job_id in COMPILE_JOBS.items():
        print(f"- {label}: {job_id}")
        share_job(job_id, EVAL_EMAIL)
    print("Done. Now submit at https://lpcv.ai/ -> Submit -> Track 1.")


if __name__ == "__main__":
    main()
