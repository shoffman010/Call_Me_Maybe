"""Show candidates from each real argument-decoding step and pause in pdb."""

from dataclasses import dataclass
import inspect
import pdb
from types import FrameType
from typing import cast

from src.argument_decoder import ArgumentDecoder, ArgumentStatus
from src.main import _generate_arguments, main
from src.prompt_encoding import ModelSDK


TRACE_LINES = {
    "if trial_text == generated_text:": "trial",
    'if status == "invalid":': "check",
    'if status == "complete":': "accept",
    ('raise ArgumentGenerationError("No valid parameter token found")'):
        "exhausted",
}


@dataclass(frozen=True)
class Candidate:
    rank: int
    token_id: int
    decoded: str
    status: ArgumentStatus | None
    decision: str


class TokenTrace(pdb.Pdb):
    """Observe the decoder's existing branches without changing its choices."""

    def __init__(self) -> None:
        super().__init__(readrc=False)
        self.trace_events: dict[int, str] = {}
        self.rank = 0
        self.prefix = ""
        self.candidates: list[Candidate] = []
        self.hide_location = False
        source, first_lineno = inspect.getsourcelines(_generate_arguments)
        filename = inspect.getfile(_generate_arguments)
        for lineno, line in enumerate(source, first_lineno):
            event = TRACE_LINES.get(line.strip())
            if event is not None:
                error = self.set_break(filename, lineno)
                if error is not None:
                    raise SystemExit(error)
                self.trace_events[lineno] = event
        if set(self.trace_events.values()) != set(TRACE_LINES.values()):
            raise SystemExit("Could not locate argument trace breakpoints.")
        self.cmdqueue.append("continue")

    def print_stack_entry(
        self, frame_lineno: tuple[FrameType, int], prompt_prefix: str = "-> "
    ) -> None:
        """Hide the repeated location at automatic trace stops only."""
        if self.hide_location:
            self.hide_location = False
            return
        super().print_stack_entry(frame_lineno, prompt_prefix)

    def user_line(self, frame: FrameType) -> None:
        """Log skipped candidates and stop only when the prefix advances."""
        if frame.f_code is not _generate_arguments.__code__:
            super().user_line(frame)
            return
        event = self.trace_events.get(frame.f_lineno)
        values = frame.f_locals
        if event == "trial":
            if self.rank == 0:
                self.prefix = values["generated_text"]
            self.rank += 1
            if values["trial_text"] == values["generated_text"]:
                self.record(values, None, "SKIP: decoded text unchanged")
        elif event == "check":
            if values["status"] == "invalid":
                decoder = cast(ArgumentDecoder, values["decoder"])
                _, reason = decoder.check(values["trial_text"])
                self.record(values, values["status"], f"REJECT: {reason}")
        elif event == "accept":
            status = values["status"]
            decision = (
                "valid but incomplete" if status == "incomplete" else status
            )
            self.record(values, status, f"ACCEPT: {decision}")
            step = len(values["generated_ids"])
            if self.rank == 1:
                candidate = self.candidates[0]
                self.message(
                    f"\nStep {step:02d} | token {candidate.token_id} | "
                    f"{candidate.decoded!r} | {candidate.status}"
                )
            else:
                self.show_table(step, values)
            self.message(f'New prefix: {values["generated_text"]}')
            self.hide_location = True
            try:
                super().user_line(frame)
            finally:
                self.hide_location = False
                self.reset_step()
        elif event == "exhausted":
            self.show_table(len(values["generated_ids"]) + 1, values)
            self.message("No valid candidate found for this step.")
            self.reset_step()
        else:
            super().user_line(frame)

    def record(
        self,
        values: dict[str, object],
        status: ArgumentStatus | None,
        decision: str,
    ) -> None:
        model = cast(ModelSDK, values["model"])
        token_id = cast(int, values["token_id"])
        piece = model.decode([token_id])
        self.candidates.append(
            Candidate(self.rank, token_id, piece, status, decision)
        )

    def show_table(self, step: int, values: dict[str, object]) -> None:
        decoder = cast(ArgumentDecoder, values["decoder"])
        fields = ", ".join(
            f"{name}: {field['type']} (required)"
            for name, field in decoder.schema.items()
        )
        self.message(f"\nStep {step:02d}")
        self.message(f"Prefix: {self.prefix or '(empty)'}")
        self.message(f"Schema: {fields or 'no parameters'}")
        self.message("")
        self.print_candidates()
        self.message("")

    def print_candidates(self) -> None:
        width = max(len(repr(row.decoded)) for row in self.candidates)
        width = max(width, len("Decoded"))
        self.message(
            f'{"Logit rank":<10}  {"Token ID":<8}  '
            f'{"Decoded":<{width}}  {"Status":<11}  Decision'
        )
        for row in self.candidates:
            status = row.status or "not checked"
            self.message(
                f"{row.rank:<10}  {row.token_id:<8}  "
                f"{row.decoded!r:<{width}}  {status:<11}  {row.decision}"
            )

    def do_candidates(self, arg: str) -> None:
        """List the stored candidate records for the current stop."""
        if self.candidates:
            self.print_candidates()
        else:
            self.message("No candidates recorded for this stop.")

    def reset_step(self) -> None:
        self.candidates.clear()
        self.rank = 0


if __name__ == "__main__":
    TokenTrace().runcall(main, showcase=False)
