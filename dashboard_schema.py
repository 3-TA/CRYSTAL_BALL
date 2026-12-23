"""Read argparse definitions without executing any NVDA operation.
Run as a subprocess from NVDA's root. Only the parser is constructed; parsing
is intercepted before the command body runs. No database is opened by this tool.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

class Captured(BaseException):
    def __init__(self, parser):
        self.parser = parser


def capture(self, *args, **kwargs):
    raise Captured(self)


def normalise(value):
    if isinstance(value, Path):
        try:
            return value.relative_to(ROOT).as_posix()
        except ValueError:
            return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def describe(parser):
    fields = []
    for a in parser._actions:
        if isinstance(a, (argparse._HelpAction, argparse._SubParsersAction)) or a.help == argparse.SUPPRESS:
            continue
        if not a.option_strings:
            continue  # Current NVDA parsers have no free positional arguments.
        flag = next((s for s in a.option_strings if s.startswith('--')), a.option_strings[0])
        kind = ('bool' if isinstance(a, argparse._StoreTrueAction) else
                'unsupported' if a.nargs not in (None, '?') or not isinstance(a, argparse._StoreAction) else
                'choice' if a.choices is not None else
                'int' if a.type is int else 'float' if a.type is float or getattr(a.type,'__name__','') == 'probability' else
                'path' if a.type is Path else 'text')
        fields.append(dict(flag=flag, aliases=a.option_strings, kind=kind,
                           default=normalise(a.default), choices=[str(x) for x in a.choices] if a.choices is not None else [],
                           help=a.help or '', required=a.required))
    return fields


def discover():
    import main
    original = argparse.ArgumentParser.parse_args
    argparse.ArgumentParser.parse_args = capture
    try:
        result = {}
        for name, argv in [('world', []), ('ollama', ['ollama','label'])] + [(n,['news',n]) for n in ('train','classify','candidates','evaluate','review-export','review-import','review-api','targeted','merge-labels','verify-export','audit-baseline','compare-semantic')]:
            try:
                main.main(argv)
            except Captured as e:
                parser = e.parser
                if name not in ('world','ollama'):
                    sub = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
                    parser = sub.choices[name]
                result[name] = describe(parser)
            else:
                raise RuntimeError(f'{name} did not expose an argparse parser')
        return result
    finally:
        argparse.ArgumentParser.parse_args = original

if __name__ == '__main__':
    print(json.dumps(discover()))
