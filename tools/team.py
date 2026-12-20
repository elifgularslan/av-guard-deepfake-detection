"""PowerShell-friendly setup. No external Python packages needed."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REPO = "EzgiYz/av-scam-detection"
URL = f"https://github.com/{REPO}.git"
TASKS = {"eyes": "serra888", "audio": "elifgularslan", "av": "EzgiYz"}


def call(*args, optional=False):
    result = subprocess.run(args, stdout=subprocess.PIPE, encoding="utf-8",
                            errors="replace", cwd=ROOT)
    if result.returncode:
        if optional:
            return None
        sys.exit(f"Failed: {args[0]} {args[1]} ({result.returncode})")
    return result.stdout.strip()


def check(condition, message):
    if not condition:
        sys.exit(message)


def private():
    info = json.loads(call("gh","repo","view",REPO,"--json","isPrivate,nameWithOwner"))
    check(info["isPrivate"] and info["nameWithOwner"].lower()==REPO.lower(),
          "Expected private repository " + REPO)


def start():
    if not (ROOT/".git").exists():
        call("git","init","-b","main")
    check(call("git","branch","--show-current")=="main","Run first setup on main.")
    if not call("git","rev-parse","--verify","--quiet","HEAD",optional=True):
        for setting in ("user.name","user.email"):
            check(call("git","config","--get",setting,optional=True),
                  f'Missing Git identity. Set git config {setting} "..." and retry.')
        files = [str(p.relative_to(ROOT)) for p in ROOT.glob("*.py")]
        call("git","add","--",".github",".gitignore","README.md","docs","modules",
             "tools","requirements.txt","01_audit.ipynb",*files)
        print(call("git","diff","--cached","--stat"))
        check(input("Commit these files and publish private repo? [y/N] ").strip().lower()=="y",
              "Stopped before commit.")
        call("git","commit","-m","chore: bootstrap AV detection team workflow and tests")
    origin = call("git","config","--get","remote.origin.url",optional=True)
    if not origin:
        call("gh","repo","create",REPO,"--private","--description",
             "Audio-visual deepfake detection | Project 12")
        call("git","remote","add","origin",URL)
    check(call("git","remote","get-url","--push","origin")==URL,"Unexpected origin.")
    private()
    if call("git","show-ref","--verify","--quiet","refs/heads/develop",optional=True) is None:
        call("git","branch","develop","main")
    call("git","-c","credential.helper=","-c","credential.helper=!gh auth git-credential",
         "push","--atomic","-u","origin","main","develop")
    call("gh","repo","edit",REPO,"--default-branch","develop")
    call("git","switch","develop")
    print("Ready: https://github.com/"+REPO)


def invite():
    private()
    base = "repos/"+REPO
    check(call("gh","api",base+"/branches/develop","--jq",".name")=="develop","Missing develop.")
    members = [TASKS["eyes"],TASKS["audio"]]
    for login in members:
        check(call("gh","api","users/"+login,"--jq",".login").lower()==login.lower(),
              "Unknown account: "+login)
    for login in members:
        call("gh","api","--method","PUT",base+"/collaborators/"+login,
             "-f","permission=push","--silent")
        print("Access requested:", login)
    issues = json.loads(call("gh","issue","list","-R",REPO,"--state","all",
                             "--limit","100","--json","number,title"))
    for branch,login in TASKS.items():
        title = f"Project 12 | {branch} | {login}"
        number = next((i["number"] for i in issues if i["title"]==title),None)
        if not number:
            url = call("gh","issue","create","-R",REPO,"--title",title,
                       "--body-file",f"modules/{branch}/TASK.md")
            number = int(url.splitlines()[-1].split("/")[-1])
        path = f"{base}/issues/{number}"
        call("gh","api","--method","POST",path+"/assignees","-f","assignees[]="+login,
             "--silent",optional=True)
        details = json.loads(call("gh","api",path))
        assigned = any(a["login"].lower()==login.lower() for a in details["assignees"])
        print(details["html_url"],login,"assigned" if assigned else "pending: retry after acceptance")


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action",choices=["start","invite"])
    action = parser.parse_args().action
    for exe in ("git","gh"):
        check(shutil.which(exe),f"Missing {exe} on PATH")
    check(call("gh","api","user","--jq",".login").lower()=="ezgiyz","Sign in as EzgiYz.")
    (start if action=="start" else invite)()
