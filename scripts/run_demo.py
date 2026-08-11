from pathlib import Path

from risk_platform.demo import run_demo

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    result = run_demo(root)
    print("Sentinel demo completed")
    print(f"Decision: {result['decision']}")
    print(f"Dashboard: {result['dashboard']}")
