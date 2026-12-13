"""Offline reviewer utility. Publish no private artifacts; print only counts and digests."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import stat
import sys

from lab_arena import collection_judge as judge
from lab_arena import collection_judge_review as review


MAX_PRIVATE_FILE_BYTES = 128 << 20


@contextmanager
def open_bounded_file(path, *, maximum, private=True):
    """Yield a validated regular file descriptor and its initial size."""
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as f:
        info = os.fstat(f.fileno())
        if (
            not stat.S_ISREG(info.st_mode)
            or private
            and (info.st_uid != os.getuid() or info.st_mode & 0o077)
        ):
            raise ValueError("input must be an owned regular private file (mode 0600)")
        if info.st_size > maximum:
            raise ValueError("input too large")
        yield f, info.st_size


def read_file(path, *, maximum=MAX_PRIVATE_FILE_BYTES, private=True):
    with open_bounded_file(path, maximum=maximum, private=private) as (f, size):
        # Probe one byte past the measured size. Only a growing file needs
        # the remaining allowance, including the byte that detects overflow.
        data = f.read(size + 1)
        if len(data) > size:
            data += f.read(maximum - size)
        if len(data) > maximum:
            raise ValueError("input too large")
        return data


def write_new(path, value):
    encoded = (
        json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        + "\n"
    ).encode()
    fd = os.open(path, os.O_WRONLY | os.O_NOFOLLOW | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())


def blind_files(jobs, batch_sha256=None):
    return {
        **({"batch_sha256": batch_sha256} if batch_sha256 else {}),
        "sample_sha256": judge.digest(jobs),
        "marks": {alias: dict.fromkeys(judge.PARTS) for alias in jobs},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sample = sub.add_parser("sample")
    sign = sub.add_parser("sign")
    verify = sub.add_parser("verify")
    approve = sub.add_parser(
        "qualify",
        help="Independently approve a measured pilot panel for correction review",
    )
    approve.add_argument("--reviewer-public-key", type=Path, required=True)
    approve.add_argument("--approver", required=True)
    approve.add_argument(
        "--allow-live",
        action="store_true",
        help="Also approve this exact measured panel for compensated collection",
    )
    approve.add_argument("--approver-private-key", type=Path, required=True)
    approve.add_argument("--attestation", type=Path, required=True)
    for command in [sample, verify, approve]:
        command.add_argument("--bundle", type=Path, required=True)
    signing_input = sign.add_mutually_exclusive_group(required=True)
    signing_input.add_argument("--jobs", type=Path, help="Blind jobs from the qualification sample")
    signing_input.add_argument("--bundle", type=Path, help="Historical full-bundle signing procedure")
    sample.add_argument("--for-qualification", action="store_true",
                        help="Check the cohort before asking humans to rate 50 runs")
    sample.add_argument("--jobs", type=Path, required=True)
    sample.add_argument("--claim-jobs", type=Path)
    sample.add_argument("--marks-template", type=Path, required=True)
    sign.add_argument("--reviewer", required=True)
    sign.add_argument("--marks", type=Path, required=True)
    sign.add_argument("--private-key", type=Path, required=True)
    for command in [sign, verify, approve]:
        command.add_argument("--receipt", type=Path, required=True)
    verify.add_argument("--public-key", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        bundle = json.loads(read_file(args.bundle)) if args.bundle else None
        if args.action == "sample":
            _, jobs = review.prepare_review(bundle, for_qualification=args.for_qualification)
            if (
                args.jobs == args.marks_template
                or args.jobs.exists()
                or args.marks_template.exists()
            ):
                raise ValueError("sample output already exists")
            extra = {}
            if args.claim_jobs:
                if args.claim_jobs in (args.jobs, args.marks_template):
                    raise ValueError("duplicate output paths")
                aliases, disputes = review.claim_review_jobs(bundle)
                write_new(args.claim_jobs, disputes)
                extra = {
                    "claim_sample_sha256": judge.digest(disputes),
                    "claim_decisions": dict.fromkeys(aliases),
                }
            write_new(args.jobs, jobs)
            write_new(
                args.marks_template,
                {
                    **extra,
                    **blind_files(
                        jobs, judge.digest(bundle) if args.for_qualification else None
                    ),
                },
            )
            print(
                json.dumps(
                    {"blind_jobs": len(jobs), "sample_sha256": judge.digest(jobs)}
                )
            )
        elif args.action == "qualify":
            approved = review.approve_qualification(
                bundle,
                json.loads(read_file(args.receipt)),
                read_file(args.reviewer_public_key, maximum=8192, private=False),
                args.approver,
                read_file(args.approver_private_key, maximum=8192),
                allow_live=args.allow_live,
            )
            write_new(args.attestation, approved)
            print(json.dumps({"attestation_sha256": judge.digest(approved)}))
        elif args.action == "sign":
            marks = json.loads(read_file(args.marks))
            private_key = read_file(args.private_key, maximum=8192)
            if args.jobs:
                batch_sha256 = marks.pop("batch_sha256")
                signed = review.sign_blind_review(
                    json.loads(read_file(args.jobs)), marks, batch_sha256,
                    args.reviewer, private_key,
                )
            else:
                signed = review.sign_review(bundle, marks, args.reviewer, private_key)
            write_new(args.receipt, signed)
            print(
                json.dumps(
                    {
                        "receipt_sha256": judge.digest(signed),
                        **({"holds": signed["report"]["holds"]} if "report" in signed else {}),
                    }
                )
            )
        else:
            report = review.verify_review(
                bundle,
                json.loads(read_file(args.receipt)),
                read_file(args.public_key, maximum=8192, private=False),
            )
            print(
                json.dumps(
                    {
                        "quality_ready": True,
                        "batch_id": report["batch_id"],
                        "blind_human_marks": report["blind_human_marks"],
                    }
                )
            )
        return 0
    except review.QualificationSampleUnavailable as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
        print(f"review failed ({type(exc).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
