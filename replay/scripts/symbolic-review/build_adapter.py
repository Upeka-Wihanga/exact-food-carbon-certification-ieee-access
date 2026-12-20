"""Compile the local FCID adapter and the pinned symbolic kernel from source."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess


KERNEL_COMMIT = "d4af4a87e01d6d67b240b0fcac678499bedb6b10"
XADD_COMMIT = "eb1dea5e501375145eb7b83a7aa7746f9788398a"


def classpath(*parts):
    return os.pathsep.join(map(str, parts))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prerequisites", type=Path, help="Directory with the four extracted prerequisite folders")
    parser.add_argument("output", type=Path, help="New directory for classes and build receipt")
    args = parser.parse_args()
    dependencies, output = args.prerequisites.resolve(), args.output.resolve()
    jdk = dependencies / "jdk-17.0.21.1+2/bin"
    kotlin = dependencies / "kotlinc"
    xadd = dependencies / f"xadd-inference-{XADD_COMMIT}"
    kernel = dependencies / f"bound_resolve-{KERNEL_COMMIT}/src/diagram"
    adapters = Path(__file__).resolve().parent / "adapter"
    java, javac = jdk / "java.exe", jdk / "javac.exe"
    compiler = [java, "-cp", kotlin / "lib/*", "org.jetbrains.kotlin.cli.jvm.K2JVMCompiler"]
    java_version = subprocess.run([java, "-version"], check=True, capture_output=True,
                                  text=True).stderr.strip()
    kotlin_version = subprocess.run([*compiler, "-version"], check=True, capture_output=True,
                                    text=True).stderr.strip()
    if "17.0.21.1" not in java_version or "1.9.24" not in kotlin_version:
        raise ValueError(f"Toolchain version mismatch: {java_version}\n{kotlin_version}")

    output.mkdir()
    classes = output / "classes"
    kclasses = output / "kclasses"
    classes.mkdir()
    kclasses.mkdir()
    includes = classpath(classes, kclasses, xadd / "lib/*", kotlin / "lib/*")
    diagram_sources = [kernel / name for name in ("Variable.java", "Integrator.java", "SingleVariableIntegrator.java")]
    xadd_source = xadd / "src/xadd/XADD.java"
    subprocess.run([javac, "-proc:none", "-encoding", "UTF-8", "-sourcepath", xadd / "src", "-cp", includes,
                    "-d", classes, xadd_source, *diagram_sources, adapters / "XADDiagram.java",
                    adapters / "KbPackageMarker.java"], check=True)
    integration = kernel / "SymbolicResolutionIntegrator.kt"
    compile_path = classpath(classes, *sorted((xadd / "lib").glob("*.jar")))
    subprocess.run([*compiler, "-kotlin-home", kotlin, "-classpath", compile_path,
                    "-d", kclasses, integration], check=True)
    subprocess.run([javac, "-proc:none", "-encoding", "UTF-8", "-cp", includes, "-d", kclasses,
                    adapters / "KnownAnswer.java", adapters / "FcidPilot.java"], check=True)
    fixture = subprocess.run([java, "-cp", includes, "KnownAnswer"], check=True, capture_output=True,
                             text=True, timeout=15).stdout.strip()
    if fixture != "PUBLISHED_BOUND_RESOLUTION_ADAPTIVE_SCORE=0.75":
        raise ValueError(f"Unexpected fixture result: {fixture}")
    receipt = {
        "java": java_version,
        "kotlin": kotlin_version,
        "xadd_commit": XADD_COMMIT,
        "kernel_commit": KERNEL_COMMIT,
        "fixture_score": 0.75,
        "input_sha256": {p.name: digest(p) for p in (
            xadd_source, *diagram_sources, integration, *sorted(adapters.glob("*.java"))
        )},
    }
    (output / "build-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(fixture)


if __name__ == "__main__":
    main()
