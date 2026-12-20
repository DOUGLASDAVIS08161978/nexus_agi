from __future__ import annotations
import argparse,json,os,shutil,subprocess,sys
from .core import ChatAPI,CodegenEngine,DockerSandbox,EventMemory,ModelGenerator,ModelReviewer,PatchEvaluator,PatchPolicy

def parse_argv(raw,label):
    try: value=json.loads(raw)
    except json.JSONDecodeError as exc: raise argparse.ArgumentTypeError(f"{label} must be JSON argv") from exc
    if not isinstance(value,list) or not value or not all(isinstance(x,str) for x in value):
        raise argparse.ArgumentTypeError(f"{label} must be a nonempty JSON string array")
    return value

def main(argv=None):
    parser=argparse.ArgumentParser(prog="omega-codegen",description="OMEGA evidence-gated code generator")
    sub=parser.add_subparsers(dest="action",required=True)
    doctor=sub.add_parser("doctor"); doctor.add_argument("--repo",default=".")
    verify=sub.add_parser("memory-verify"); verify.add_argument("--memory",default=".omega/codegen.jsonl")
    run=sub.add_parser("run"); run.add_argument("--repo",required=True); run.add_argument("--task",required=True)
    run.add_argument("--primary-command",required=True); run.add_argument("--independent-command",required=True)
    run.add_argument("--allowed-paths",required=True); run.add_argument("--protected-paths",default="")
    run.add_argument("--image",required=True); run.add_argument("--memory",default=".omega/codegen.jsonl")
    run.add_argument("--endpoint",default=os.getenv("OMEGA_LLM_ENDPOINT","")); run.add_argument("--model",default=os.getenv("OMEGA_LLM_MODEL",""))
    run.add_argument("--review-endpoint",default=os.getenv("OMEGA_REVIEW_ENDPOINT","")); run.add_argument("--review-model",default=os.getenv("OMEGA_REVIEW_MODEL",""))
    args=parser.parse_args(argv)
    if args.action=="doctor":
        git=shutil.which("git"); docker=shutil.which("docker")
        check=subprocess.run(["git","-C",args.repo,"rev-parse","--is-inside-work-tree"],capture_output=True) if git else None
        print(json.dumps({"python":sys.version.split()[0],"git":bool(git),"docker":bool(docker),
                          "git_worktree":bool(check and check.returncode==0)},indent=2))
        return 0 if git and check and check.returncode==0 else 1
    if args.action=="memory-verify":
        print(json.dumps(EventMemory(args.memory).verify(),indent=2)); return 0
    if not args.endpoint or not args.model: parser.error("set OMEGA_LLM_ENDPOINT and OMEGA_LLM_MODEL or pass --endpoint/--model")
    primary=parse_argv(args.primary_command,"primary command")
    independent=parse_argv(args.independent_command,"independent command")
    if primary==independent: parser.error("independent command must differ")
    generator=ModelGenerator(ChatAPI(args.endpoint,args.model,"OMEGA_LLM_API_KEY"))
    reviewer=None
    if args.review_endpoint and args.review_model:
        reviewer=ModelReviewer(ChatAPI(args.review_endpoint,args.review_model,"OMEGA_REVIEW_API_KEY"))
    allowed=[x.strip() for x in args.allowed_paths.split(",") if x.strip()]
    protected=[x.strip() for x in args.protected_paths.split(",") if x.strip()]
    evaluator=PatchEvaluator(DockerSandbox(args.image),PatchPolicy(allowed,protected))
    engine=CodegenEngine(generator,evaluator,EventMemory(args.memory),reviewer)
    result=engine.run(args.task,args.repo,primary,independent)
    print(json.dumps(result,indent=2))
    return 0 if result["best_candidate"] else 2

if __name__=="__main__": raise SystemExit(main())
