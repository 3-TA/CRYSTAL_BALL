"""Single entry point: world-state, fast classifier, independent Ollama labeller."""
import sys

def main(argv=None):
    args=list(sys.argv[1:] if argv is None else argv)
    if args and args[0] in {'ollama','slm'}:
        from ollama_labeler.cli import main as run
        if len(args)>1 and args[1] in {'label','relabel'}: return run(args[2:])
        return run(args[1:])
    if args and args[0]=='news':
        if len(args)>1 and args[1]=='relabel':
            from ollama_labeler.cli import main as run
            return run(args[2:])
        from news_classifier.cli import main as run
        return run(args[1:] or ['--help'])
    from world_state.cli import run
    return run(args)

if __name__=='__main__': raise SystemExit(main())
