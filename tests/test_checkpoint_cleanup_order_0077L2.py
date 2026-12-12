"""Guard smoke-step saving and the streaming-cache shutdown order."""

import ast
import inspect
import sys

import train_model


def test_max_run_steps_is_already_part_of_0077k(monkeypatch):
    monkeypatch.setattr(sys, 'argv', [
        'train_model.py', '--resume-from', 'healthy_checkpoint',
        '--total-steps', '160000', '--max-run-steps', '5',
        '--gradient-accumulation-weighting', 'supervised_tokens',
    ])
    args = train_model.parse_args()
    assert args.max_run_steps == 5
    assert args.total_steps == 160000
    assert args.gradient_accumulation_weighting == 'supervised_tokens'


def test_final_save_precedes_streaming_cache_close():
    main = ast.parse(inspect.getsource(train_model.main)).body[0]

    def calls(nodes, name):
        return [node for root in nodes for node in ast.walk(root)
                if isinstance(node, ast.Call) and ast.unparse(node.func) == name]

    save, = calls(main.body, 'trainer.save')
    close, = calls(main.body, 'trainer.streaming_cache.close')
    shutdown, = [node for node in main.body if isinstance(node, ast.Try)
                 and close in calls(node.finalbody, 'trainer.streaming_cache.close')]
    guard, = [node for node in shutdown.body if isinstance(node, ast.If)
              and save in calls(node.body, 'trainer.save')]
    assert isinstance(guard.test, ast.BoolOp) and isinstance(guard.test.op, ast.And)
    assert {'args.checkpoint_dir', 'trainer.step % trainer.save_interval != 0'} <= {
        ast.unparse(term) for term in guard.test.values
    }
    assert save.lineno < close.lineno
