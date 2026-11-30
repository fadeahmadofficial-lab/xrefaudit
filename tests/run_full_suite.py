"""Runs the whole XRefAudit test suite, including the two regression tests, on the author's computer.

It finds every data file the regression tests need by its recorded SHA-256 anywhere under the Paper 3 folder,
copies them into a fresh temporary folder (nothing in the Paper 3 folder is changed or overwritten), sets the
environment variables the tests read, runs pytest, and writes a new log file into xrefaudit_evidence/.

Usage (from any folder):
    python run_full_suite.py "D:\\SRMIST PHD\\paper3"
Extra arguments go to pytest, e.g. only the Phase 0 tests:
    python run_full_suite.py "D:\\SRMIST PHD\\paper3" -k phase0
Needs numpy and pytest:  python -m pip install numpy pytest
Runtime: about 20-40 minutes (Phase 0 ~6, Phase 2 ~7, synthetic ~6 minutes on the cloud machine)."""
import datetime
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

MAX_BYTES = 20 * 1024 * 1024            # data files are small; skip anything larger (image archives)
EXT = (".npz", ".json", ".py", ".md", ".csv", ".txt", ".zip")

P0 = {  # Phase 0 inputs, legacy scoring code, earlier results and protocol (as hashed in the Phase 0 run)
    "b9d63dbff0f9f34755807b6df79476a57f6953faa88e3aa5bab3dd204fc9798e": "p0/inputs/markups.json",
    "9962824cbf19cfca2efd6c0d55ab17a26ef978f39b4c5806a893297d3a5d1057": "p0/inputs/v4_monet.npz",
    "1052d4298696de2d81ada06bc3d78b139ff7a5e674acc6da8a315d8e194a54b2": "p0/inputs/v5_logits_seed11.npz",
    "de1354f102a9bd94928a1851a0200807b058dfa54dbde826c1e4dba7547abdfd": "p0/inputs/v5_logits_seed12.npz",
    "c3c3934d577ecb2123ffb3638b05b0ddd301dddffcbf97e2f81cd2ba990770ea": "p0/inputs/v5_logits_seed13.npz",
    "a8abf99b1a4da5a167e9726b641635847378e1f14c8e7496fbfdee3ef7d6061f": "p0/inputs/v5_logits_seed14.npz",
    "8883e9748a3d0babd562203593f529c8f1a486e252ea97e82ba26e769937f633": "p0/inputs/v5_logits_seed15.npz",
    "c25f13620e0ecf21acbc933f592889a50c8ea34c7ec124de8d163981eaf181a8": "p0/inputs/v5_logits_seed16.npz",
    "561087af90707bb80ef1455dde4680b5cb9cb452a07059fbce1e50b8744e43a1": "p0/inputs/v5_logits_seed17.npz",
    "a8f7f2ffa89406eb0429bc3d2494eb13d247192c94295712eb562263be11ac11": "p0/inputs/v5_logits_seed18.npz",
    "3f3d409cd1942fba6b88c9a865bdd54071b27fa8a864954a40f55c13cf671848": "p0/inputs/v5_refs.npz",
    "bbf9817522a3531507b4145b476d43f69c89cd4624099c8d196cef1bd4b6a17f": "p0/inputs/v5a_logits_seed11.npz",
    "b6afe93c7a476fe92e201072168e5c697f187a68a815f8d1f3ec67b4163a3de3": "p0/inputs/v5a_logits_seed12.npz",
    "a2fd3508fb5fed2ff42bdd4056e4b7f84f12ca8a851df1ca824d09192e5b84eb": "p0/inputs/v5a_logits_seed13.npz",
    "91b69f0393b29677492eff6017f5bb441063de58219e505feadf07e10d459d3f": "p0/inputs/v5a_logits_seed14.npz",
    "4edec082ec418f361ae91b02edb37688726b9db556fc33ee553a342417110ad0": "p0/inputs/v5a_logits_seed15.npz",
    "fbec61fea4df4fa129c49b13db667c5d0ffb81ca3042338302a538f03dd63de6": "p0/inputs/v5a_logits_seed16.npz",
    "7f8b220d5f0ac17b8c31559b7dbcaa0e1d38a0722905e291e76e50abb7eb8096": "p0/inputs/v5a_logits_seed17.npz",
    "95b74842ce669b767393ba737dd0d32b6419b677dec8185b90220d3abf033376": "p0/inputs/v5a_logits_seed18.npz",
    "b5d475547d369962445fd53379e69423c878c5156e5e08dd337d2cd9c226e078": "p0/inputs/v6_bridge_seed11.npz",
    "50cb5350447dc5b19d8d284b37438d124eaf2ca415fe61f3ec13b6b2a32dc7e3": "p0/inputs/v6_bridge_seed12.npz",
    "0e41324a7cf3768a47909b25bd2e7de2c21f2883bd60a9ca81bcb168404147be": "p0/inputs/v6_logits_A1_seed11.npz",
    "1111cccc215b5ad3b06c5b41015c8f64eb2967f97c824e0cf5fde6c1b2fd9c11": "p0/inputs/v6_logits_A1_seed12.npz",
    "02f1fac964c7f21ed38d613caa6eb84af03b859944288228f645b9e1666b706b": "p0/inputs/v6_logits_A1_seed13.npz",
    "87c0fd3e9eb58f4aba117eb56f47d8519c6b276df4d314ac3b4040ecefe73b94": "p0/inputs/v6_logits_A1_seed14.npz",
    "58fcb1bced1aedcf76e9ef015a07fb46e73619215bcfe9e3aaeaa023a040f568": "p0/inputs/v6_logits_A1_seed15.npz",
    "710211bd21b482cf448da618b1df28b4f63829792f49961df7b27009faecb05c": "p0/inputs/v6_logits_A1_seed16.npz",
    "bd119dd660f58b74d163952ada50a0ab4eea876ded3d44286b487d52eab80492": "p0/inputs/v6_logits_A1_seed17.npz",
    "1e4b96139cc41e930face79337e26db3914ebd8f94eecaedffa8bad58c0dce42": "p0/inputs/v6_logits_A1_seed18.npz",
    "ebb106a341f35ea5a3c55faf84f083efd33f5c8a76e3b196383cd6c8752cc7bf": "p0/inputs/v6_logits_A2_seed11.npz",
    "dadc412d2649ed1651ad83743e61b04207209afa1f63c32096a8ce4498b86706": "p0/inputs/v6_logits_A2_seed12.npz",
    "2cf524c4a608adf20ec5c68352a5ffd7aa454c511c4b3e601d2d89f6e2e532f3": "p0/inputs/v6_logits_A2_seed13.npz",
    "77a8fcfd7766b5fd5efd9a4e44bb3c3a5ded4398f56111529d06cc230d5ef561": "p0/inputs/v6_logits_A2_seed14.npz",
    "c6449d3d498f8692cf5159af64c3350a1f0e627b6145ce76afe8f359e973987e": "p0/inputs/v6_logits_A2_seed15.npz",
    "c7811c75f434504fff351096596a5313057c83ceabe68b636408fd98af6e48d7": "p0/inputs/v6_logits_A2_seed16.npz",
    "3638194614994eff0ef7aa71631bf353ec4f73a58a3a126b13f170334723e64b": "p0/inputs/v6_logits_A2_seed17.npz",
    "bbe051019d38b82aadcd7538c3cf54d1d203a9450d6ec63d42a9f371193eabda": "p0/inputs/v6_logits_A2_seed18.npz",
    "a5348b304e5358b9a69cc9fe0e1d80e1417e14e0cf642190cb35714628e94fc2": "p0/inputs/v6_logits_A3_seed11.npz",
    "9cbba41450d3b76bffa0bd8b75f65911bc8f1ab73d3451e2eb01bce036f0ee5e": "p0/inputs/v6_logits_A3_seed12.npz",
    "6021e574eee785a8daef36bf49e6c8747af00cad1dc07e23f6936d115d0739f9": "p0/inputs/v6_logits_A3_seed13.npz",
    "3ae56ef860e59726a999910c3984ff79e76aff9cc1dd3f049b3fcf13dee3db16": "p0/inputs/v6_logits_A3_seed14.npz",
    "96b16ee0915cf989461347cf49a7ae9344c3fea720be5a7232cb647d1d9570ac": "p0/inputs/v6_logits_A3_seed15.npz",
    "739b6b8b8ca3b4230e264ad8e9f27cac0c4c3b199b8595ff121f394bcb6a1f58": "p0/inputs/v6_logits_A3_seed16.npz",
    "cee2350cdef9ba8520a82b5300bd58ef18ef6c0da8e2b9d17c967066c94132fc": "p0/inputs/v6_logits_A3_seed17.npz",
    "d96cada20efd8af4cd39bb67402c4e118351ed400e8d27f34574f94827a491a1": "p0/inputs/v6_logits_A3_seed18.npz",
    "a5f35442f8cd116d7bd2f29350e1f7704f80275e167f12fd019ba95fee6b116c": "p0/code/phase0.py",
    "2953b4e59e7a1c82932a3bb5215a0d63e5f8548228a3dc8950daaf94404fd911": "p0/code/v5_lib_score.py",
    "c1ecc223652d623b6dcb845677c3dbed4d4ed35cb8a35c6afe512322e4a26501": "p0/code/v5_score_driver.py",
    "4a779cb49c2553b349bd02d14caade932b8290072816b35abf29e0a5d399b21f": "p0/code/v5a_lib_extra.py",
    "031695a58ff21664ea68d22780f45061142ac08c7fff5e93727b5e3b92fc504e": "p0/code/v6_score_driver.py",
    "fb05cc390431d2ab4b99d492988b73221bf234052c942786b2e93e1f1832f3c3": "p0/code/v7_score_driver.py",
    "6daf30158c2d0c6e486f6e688bc913e2dafd72cfcaedeead9dc3cac47f6c5142": "p0/code/v8_floor.py",
    "2ac6f04b53d5e41638713ee2a9aaec9f6332f021d1739e6b4d766802d88e0f2c": "p0/refs/results_v5.json",
    "1056fe8113bac91143f1b8ddc5ba2c0c04ebba0280cc9161cf1ba7dc55f0ffd8": "p0/refs/results_v6.json",
    "0cec8c80c0cd45725455896cb62c2984d1be85974026203d2f182946f5593461": "p0/refs/results_v7.json",
    "5467878de66df4ecb54bf44e122b7519afdc8bbd5c77e617b0e0b515a395b2be": "p0/phase0_protocol.md",
    "123f15a50ba412e96957cedba84e293eb90d482663808d5bb1357b3c11aad878": "p0/results_phase0.json",
}
P2 = {  # Phase 2 recorded inputs (canonical names), training output archives, expected hashes, results
    "16b0169995d31f014ae157c8badc241525d6be38bcebf5097e7a1e291ede1f63": "p2/inputs/exclude_eval_p2.txt",
    "b0aa42edfcad97d2722b7280c2f4815e3c53402eae244ae7ba0f04e35f817cb4": "p2/inputs/eval_pool_final_p2.csv",
    "ab86d9de624b1ed555cb786f19ceea29381be66a2f4b3dcf60da75fe7a6f86bf": "p2/inputs/exclude_eval_p2_s17.txt",
    "4aae270ed3c8c724e96b73fd7b42b5c5c6c1093ab9dce0e9b1760e1a84848f57": "p2/inputs/eval_pool_final_p2_s17.csv",
    "a60ca075e0f5f32b4e43b1e453e6b428140109b2f452866dd1efbebae362857d": "p2/inputs/p2_eval_labels.csv",
    "8ba8541d134596f60d00168387c7c133ed2d935cb33998b52bea69c690203f93": "p2/inputs/p2_arm_hashes.json",
    "7cd888ce6ce75272c99eb4a1432ae50bc949c6a76a6f5ad54f0b0777075a40ba": "p2/p2_train_A0_outputs.zip",
    "f2788d25c868bdbb832693ab4f93251044b1facb09125357e176b69ccba72ea1": "p2/p2_train_A3_outputs.zip",
    "6fff6b5312e2258b2cb8f87962348333ebe847de7ccdaa888548500614ff96e0": "p2/expected_sha.json",
    "9a88fb1d96a33098a28ad839274c03ec778b869985792bed0f51e19770b9b5ca": "p2/results_phase2.json",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main(root, extra=()):
    extra = list(extra)
    root = os.path.abspath(root)
    pkg = os.path.join(root, "xrefaudit")
    ev = os.path.join(root, "xrefaudit_evidence")
    if not os.path.isdir(os.path.join(pkg, "src", "xrefaudit")):
        sys.exit(f"{pkg} does not contain the package (src/xrefaudit).")
    try:
        import numpy  # noqa: F401
        import pytest  # noqa: F401
    except ImportError as e:
        sys.exit(f"{e}. Install with:  {sys.executable} -m pip install numpy pytest")
    want = dict(P0, **P2)
    found = {}
    print(f"Searching {root} for {len(want)} files by SHA-256 ...", flush=True)
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in ("xrefaudit", "__pycache__", ".git")]
        for f in fn:
            p = os.path.join(dp, f)
            if not f.endswith(EXT) or os.path.getsize(p) > MAX_BYTES:
                continue
            h = sha(p)
            if h in want and want[h] not in found:
                found[want[h]] = p
    missing = sorted(set(want.values()) - set(found))
    if missing:
        sys.exit(f"Not found under {root}: {missing}")
    tmp = tempfile.mkdtemp(prefix="xrefaudit_suite_")
    for dst, src in found.items():
        os.makedirs(os.path.dirname(os.path.join(tmp, dst)), exist_ok=True)
        shutil.copyfile(src, os.path.join(tmp, dst))
    logits = os.path.join(tmp, "p2", "logits")
    for z in ("p2_train_A0_outputs.zip", "p2_train_A3_outputs.zip"):
        zipfile.ZipFile(os.path.join(tmp, "p2", z)).extractall(logits)
    env = dict(os.environ, PYTHONPATH=os.path.join(pkg, "src"), PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               XREFAUDIT_P2_LOGITS=logits, XREFAUDIT_P2_INPUTS=os.path.join(tmp, "p2", "inputs"),
               XREFAUDIT_P2_EXPECTED=os.path.join(tmp, "p2", "expected_sha.json"),
               XREFAUDIT_P2_RESULTS=os.path.join(tmp, "p2", "results_phase2.json"),
               XREFAUDIT_P0_LEGACY=os.path.join(tmp, "p0", "code"),
               XREFAUDIT_P0_PROTOCOL=os.path.join(tmp, "p0", "phase0_protocol.md"),
               XREFAUDIT_P0_INPUTS=os.path.join(tmp, "p0", "inputs"), XREFAUDIT_P0_REFS=os.path.join(tmp, "p0", "refs"),
               XREFAUDIT_P0_RESULTS=os.path.join(tmp, "p0", "results_phase0.json"))
    os.makedirs(ev, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(ev, f"full_suite_{platform.system().lower()}_{stamp}.log")
    import numpy
    head = [f"start {stamp} | {platform.platform()} | Python {sys.version.split()[0]} | numpy {numpy.__version__}"
            f" | pytest arguments {extra}",
            f"{len(found)} data files found by SHA-256 and copied to {tmp}"]
    for dp, dn, fn in os.walk(os.path.join(pkg, "src")):
        dn[:] = [d for d in dn if d != "__pycache__"]
        for f in sorted(fn):
            if f.endswith(".py"):
                head.append(f"{sha(os.path.join(dp, f))}  {os.path.relpath(os.path.join(dp, f), pkg)}")
    print("\n".join(head), flush=True)
    with open(log_path, "x", encoding="utf-8") as log:
        log.write("\n".join(head) + "\n")
        proc = subprocess.Popen([sys.executable, "-m", "pytest", "-v", "-s", "-p", "no:cacheprovider", "tests"] + extra,
                                cwd=pkg, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = proc.wait()
        log.write(f"exit {rc}\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\nexit {rc} | log written to {log_path}")
    sys.exit(rc)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."),
         sys.argv[2:])
