"""The interactive SN71 miner menu: submit, review, raise and stop funding keys."""

from __future__ import annotations

import argparse
from datetime import datetime
from decimal import Decimal

import requests

from lab_arena import collection_cli
from lab_arena.collection_pool import LIVE_RESEARCH_POOL_SCOPE
from lab_arena.miner_submit import MinerSubmissionError, _api_base_url


class _Back(Exception):
    """Return to the main menu."""


def _say(text=""):
    print(text, flush=True)


def _fail(code):
    _say(collection_cli._ERROR_GUIDANCE.get(code, "Something went wrong. Nothing changed."))


def _label(entry):
    provider = entry.get("funded_provider")
    if entry["task_scope"] != LIVE_RESEARCH_POOL_SCOPE:
        return "OpenRouter"
    # Deepline funds only research. An OpenRouter key can fund either, so name the research one.
    return {"deepline": "Deepline", "openrouter": "OpenRouter (research)"}.get(provider, "OpenRouter + Deepline")


def _added(entry):
    try:
        day = datetime.fromisoformat(str(entry.get("created_at")).replace("Z", "+00:00"))
    except ValueError:
        return ""
    return f"added {day:%b} {day.day}"


def _payment_label(epoch, payment):
    status = payment.get("status")
    if status == "confirmed":
        value = payment.get("paid_alpha_rao")
        if (isinstance(value, str) and value.isascii() and value.isdecimal() and len(value) <= 20
                and int(value) < 2**64 and type(payment.get("distribution_epoch")) is int
                and payment["distribution_epoch"] == epoch + 1):
            return f"Paid {Decimal(value).scaleb(-9):.9f} ALPHA in epoch {epoch + 1}"
    return {"awaiting_signature": "Awaiting signature", "pending_receipt": "Awaiting receipt",
            "under_review": "Under review"}.get(status, "Payment unavailable")


def _recent_rewards(targets):
    if not isinstance(targets, list) or not targets:
        return
    _say("\nRecent rewards for this hotkey")
    for target in targets[:3]:
        if not isinstance(target, dict) or type(target.get("epoch")) is not int:
            continue
        epoch = target["epoch"]
        payment = target.get("payment")
        if not isinstance(payment, dict) or not isinstance(payment.get("status"), str):
            continue
        estimate = payment.get("status") == "awaiting_signature"
        value = target.get("quote_microusd" if estimate else "target_microusd")
        label = "estimate" if estimate else "target"
        amount = f"{collection_cli.dollars(value)} {label}" if type(value) is int else "Amount unavailable"
        _say(f"  {epoch}   {amount}   {_payment_label(epoch, payment)}")


def _table(entries):
    rows = []
    for entry in entries:
        limit, left = collection_cli.submission_cap(entry)
        rows.append((
            _label(entry),
            collection_cli.dollars(limit) + " limit" if limit is not None else "Cap unavailable",
            collection_cli.dollars(left) + " of cap left" if left is not None else "",
            _added(entry) + (" (reserve)" if entry.get("priority") == 0 else ""),
        ))
    widths = [max(len(row[i]) for row in rows) for i in range(3)]
    for number, (row, entry) in enumerate(zip(rows, entries), 1):
        _say(f"  {number}. {row[0]:<{widths[0]}}   {row[1]:>{widths[1]}}   {row[2]:>{widths[2]}}   {row[3]}".rstrip())
        _say(f"     Registration ID {entry['registration_id']}")


def _choose(prompt, count):
    while True:
        answer = input(prompt).strip()
        if not answer:
            raise _Back
        if answer.isdigit() and 1 <= int(answer) <= count:
            return int(answer)
        _say(f"Enter a number from 1 to {count}.")


def _yes(prompt):
    return input(prompt).strip().lower() in ("y", "yes")


class Menu:
    def __init__(self, args, wallet, session=requests):
        self.args, self.wallet, self.session = args, wallet, session
        self.base = _api_base_url(args.api_base_url) + "/arena/v1/collection/"
        self.keypair = None

    def _statement(self):
        response = collection_cli.read_statement(self.base, self.keypair, "live", self.session)
        if not 200 <= response.status_code < 300:
            raise MinerSubmissionError("collection_statement_unavailable")
        return response.json()

    def submissions(self, statement=None):
        if statement is None:
            statement = self._statement()
        # Oldest first, so a submission keeps its number when more are added.
        return sorted(collection_cli.standing_submissions(statement),
                      key=lambda e: (str(e.get("created_at")), e["registration_id"]))

    def _pick(self, verb):
        entries = self.submissions()
        if not entries:
            _say("You have no active submissions.")
            raise _Back
        _say("\nYour submissions")
        _table(entries)
        index = 0 if len(entries) == 1 else _choose(f"\nWhich submission {verb}? (1-{len(entries)}): ", len(entries)) - 1
        entry = entries[index]
        _say(f"\nSelected registration {entry['registration_id']}")
        return entry

    def view(self):
        statement = self._statement()
        entries = self.submissions(statement)
        if entries:
            _say("\nYour submissions")
            _table(entries)
            _say("The cap is your spending permission. Check your provider balance separately.")
            _say("Assignments depend on approved work, available credit and funding priority.")
        else:
            _say("\nYou have no active submissions.")
        _recent_rewards(statement.get("weight_targets"))

    def increase(self):
        entry = self._pick("do you want to increase")
        current = collection_cli.confirmed_limit(entry)
        room = collection_cli.MAX_LIMIT_MICROUSD - current
        room -= room % collection_cli.MIN_INCREASE_MICROUSD
        if room < collection_cli.MIN_INCREASE_MICROUSD:
            _say("This submission is already at the $10,000.00 maximum.")
            return
        while True:
            text = input("\nIncrease spending capacity by: ")
            if not text.strip():
                raise _Back
            try:
                added = collection_cli.increase_amount(text)
            except MinerSubmissionError as exc:
                if exc.code != "collection_cap_maximum":
                    _say("Enter a dollar amount, like $50.")
                    continue
                added = None
            if added is None or added > room:
                _say(f"The most one submission can have is $10,000.00. You can add up to {collection_cli.dollars(room)}.")
                continue
            break
        _say(f"\nYour spending limit will go from {collection_cli.dollars(current)} to {collection_cli.dollars(current + added)}.")
        if not _yes("Confirm the increase? (y/n): "):
            _say("Cancelled. Nothing changed.")
            return
        try:
            collection_cli.send_increase(self.base, self.keypair, entry, added, self.session)
        except KeyboardInterrupt:
            _say("\nInterrupted. Check View my submissions to see whether the increase went through.")
            raise
        _say(f"\nDone. Your spending limit is now {collection_cli.dollars(current + added)}.")
        try:
            left = next((collection_cli.submission_cap(e)[1] for e in self.submissions()
                         if e["registration_id"] == entry["registration_id"]), None)
        except (MinerSubmissionError, requests.RequestException, ValueError, KeyError, TypeError):
            left = None
        if left is not None:
            _say(f"{collection_cli.dollars(left)} of cap left. Check your provider balance separately.")
        else:
            _say("Remaining cap unavailable. Check View my submissions.")

    def stop(self):
        entry = self._pick("do you want to stop")
        _say("Stopping ends new charges right away. Calls already sent may still be billed.")
        if not _yes("Stop this submission? (y/n): "):
            _say("Cancelled. Nothing changed.")
            return
        done = {}
        code = collection_cli.run(self._command("collection-revoke", registration_id=entry["registration_id"]),
                                  lambda _args: self.keypair, session=self.session, report=done.update)
        if code == 0:
            _say("Stopped. This key won't fund new work.")

    def _submit(self, provider):
        name = {"openrouter": "OpenRouter", "deepline": "Deepline"}[provider]
        while True:
            text = input(f"\nSpending limit for this {name} key, in dollars: ")
            if not text.strip():
                raise _Back
            try:
                limit = collection_cli.increase_amount(text)
                break
            except MinerSubmissionError as exc:
                _say("The most one submission can have is $10,000.00." if exc.code == "collection_cap_maximum"
                     else "Enter a dollar amount, like $20.")
        options = {"spend_limit_usd": str(limit / 1_000_000)}
        if provider == "deepline":
            options.update(task_scope=LIVE_RESEARCH_POOL_SCOPE, fund_provider="deepline")
        _say(f"\nPlease read the agreement for your {name} key.\n")
        done = {}
        code = collection_cli.run(self._command("collection-register", **options),
                                  lambda _args: self.keypair, session=self.session, report=done.update)
        if code == 0:
            _say(f"\nSubmitted. Your {name} key can fund work up to {collection_cli.dollars(limit)}.")
            _say(f"Registration ID {done['registration_id']}")

    def submit_openrouter(self):
        self._submit("openrouter")

    def submit_deepline(self):
        self._submit("deepline")

    def _command(self, command, **options):
        defaults = dict(
            mode="live", task_scope=None, fund_provider=None, public_company_scrapes=False, deepline_key=None,
            replace_registration_id=None, replace_active=False, attested_vault=False, legacy_kms=False,
            inference_model=None, max_slots_per_day=None, spend_limit_usd=None, daily_cap_usd=None,
            accept_offer=None, priority=None, accept_terms=None, registration_id=None,
        )
        return argparse.Namespace(**{**vars(self.args), **defaults, **options, "command": command})

    def run(self):
        actions = (
            ("Submit an OpenRouter key", self.submit_openrouter),
            ("Submit a Deepline key", self.submit_deepline),
            ("View my submissions", self.view),
            ("Increase spending cap for existing submission", self.increase),
            ("Stop a submission", self.stop),
        )
        _say("\nLeadpoet SN71 miner\n")
        if self.args.hotkey_uri is None:
            if self.args.wallet_name is None:
                self.args.wallet_name = input("Wallet name [default]: ").strip() or "default"
            if self.args.hotkey_name is None:
                self.args.hotkey_name = input("Hotkey name [default]: ").strip() or "default"
        from bittensor_wallet.errors import KeyFileError, PasswordError, WalletError

        try:
            self.keypair = self.wallet(self.args)
            address = self.keypair.ss58_address
        except (KeyFileError, PasswordError, WalletError, OSError):
            _say("Couldn't open that hotkey. Check the wallet and hotkey names.")
            return 2
        _say(f"Hotkey: {address}")
        while True:
            _say("\nWhat would you like to do?")
            for number, (label, _) in enumerate(actions, 1):
                _say(f"  {number}. {label}")
            _say(f"  {len(actions) + 1}. Quit")
            answer = input(f"\nChoose 1-{len(actions) + 1}: ").strip()
            if answer == str(len(actions) + 1) or answer.lower() in ("q", "quit", "exit"):
                return 0
            if not (answer.isdigit() and 1 <= int(answer) <= len(actions)):
                _say(f"Enter a number from 1 to {len(actions) + 1}.")
                continue
            try:
                actions[int(answer) - 1][1]()
            except _Back:
                continue
            except MinerSubmissionError as exc:
                _fail(exc.code)
            except (requests.RequestException, ValueError, KeyError, TypeError):
                _say("Couldn't reach Leadpoet. Nothing changed. Try again in a moment.")


def main(args, wallet, session=requests):
    try:
        return Menu(args, wallet, session).run()
    except (KeyboardInterrupt, EOFError):
        _say()
        return 130
