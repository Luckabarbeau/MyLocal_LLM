"""Checkpoint prompt worker. One frozen model per process, fresh KV per prompt."""
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from time import perf_counter

from .model_health import frozen


def load(path, expected):
    from mini_llm.generation import GenerationSession, NativeGeneratorAdapter
    from mini_llm.legacy_generation import TextGenerator
    from mini_llm.model_loading import load_native_checkpoint

    with frozen(Path(path)) as root:
        step = json.loads((root / 'training_state.json').read_text()).get('step')
        if expected is not None and step != expected:
            raise ValueError(f'Report step {expected} differs from checkpoint step {step}')
        native = load_native_checkpoint(root, execution_policy='reference')
    generator = TextGenerator(native.model, native.tokenizer, max_context=native.context_length)
    return GenerationSession(NativeGeneratorAdapter(generator)), step


def conversation_prompt(model, turns, message, tokens):
    current = f'User: {message}\nAssistant:'
    budget = model.context_length - tokens
    kept = []
    for user, reply in reversed(turns):
        prefix = f'User: {user}\nAssistant:{reply}\n'
        candidate = prefix + current
        if len(model.encode(candidate)) > budget:
            break
        current = candidate
        kept.append(prefix)
    # GenerationSession caps output if the current message alone uses the reserve.
    return current, len(turns) - len(kept)


def main():
    output = sys.stdout
    def emit(**event):
        print(json.dumps(event), file=output, flush=True)

    with redirect_stdout(sys.stderr):
        session = None
        for line in sys.stdin:
            request = json.loads(line)
            if session is None:
                session, step = load(request['path'], request['step'])
            emit(step=step)
            # Text deltas can lag sampled tokens for incomplete UTF-8 sequences.
            sampler = session.sampler
            first = None
            def timed_sample(*args, **kwargs):
                nonlocal first
                token = sampler(*args, **kwargs)
                if first is None:
                    first = perf_counter()
                return token

            session.sampler = timed_sample
            start = perf_counter()
            try:
                prompt, dropped, stops = request['prompt'], 0, ()
                if 'turns' in request:
                    prompt, dropped = conversation_prompt(session.model, request['turns'], prompt, request['tokens'])
                    stops = ('\nUser:',)
                for event in session.stream(prompt, max_tokens=request['tokens'], stop=stops, **request['sampling']):
                    if event['kind'] == 'content':
                        emit(text=event['text'])
            finally:
                session.sampler = sampler
            elapsed = perf_counter() - start
            count = len(session.generated_ids)
            emit(done=session.reason, tokens=count, rate=count / elapsed, dropped=dropped,
                 first_ms=(first - start) * 1000 if count else None)


if __name__ == '__main__':
    main()
