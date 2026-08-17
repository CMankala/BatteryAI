#!/usr/bin/env python3
"""mcp_thermal_server.py – Thermal model MCP server

Provides a minimal JSON‑RPC 2.0 interface used by the orchestrator's
``MCP_REGISTRY`` entry ``thermal-model``. It supports two methods:

* ``estimate_thermal_runaway_risk`` – given a temperature (°C) and state‑of‑charge
  percentage, returns a simple risk assessment.
* ``calculate_cooling_capacity`` – returns a mock cooling power requirement
  based on battery temperature and ambient temperature.
"""

import sys
import json


def estimate_thermal_runaway_risk(temperature_c, soc_percent):
    """Return a risk level.

    Parameters
    ----------
    temperature_c: float
        Battery temperature in degrees Celsius.
    soc_percent: float
        State‑of‑charge as a percentage (0‑100).

    Returns
    -------
    dict
        ``{"risk": "HIGH"/"LOW", "details": <str>}``
    """
    if temperature_c > 60 and soc_percent > 80:
        return {"risk": "HIGH", "details": "Potential thermal runaway"}
    return {"risk": "LOW", "details": "Within safe operating limits"}


def calculate_cooling_capacity(temperature_c, ambient_c):
    """Return mocked cooling power (kW) needed to bring temperature to ambient.
    """
    delta = max(0.0, temperature_c - ambient_c)
    # Simple linear model: 0.1 kW per °C above ambient
    power_kw = round(delta * 0.1, 2)
    return {"cooling_power_kw": power_kw}


def handle_mcp_request():
    raw = sys.stdin.readline()
    if not raw:
        return False
    try:
        request = json.loads(raw)
        method = request.get("method")
        params = request.get("params", {})
        req_id = request.get("id")
        if method == "estimate_thermal_runaway_risk":
            result = estimate_thermal_runaway_risk(
                temperature_c=float(params.get("temperature_c", 25)),
                soc_percent=float(params.get("soc_percent", 50)),
            )
        elif method == "calculate_cooling_capacity":
            result = calculate_cooling_capacity(
                temperature_c=float(params.get("temperature_c", 25)),
                ambient_c=float(params.get("ambient_c", 20)),
            )
        else:
            result = {"error": f"Method '{method}' not supported"}
        response = {"jsonrpc": "2.0", "result": result, "id": req_id}
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()
    except Exception as e:
        err = {
            "jsonrpc": "2.0",
            "error": {"code": -32603, "message": str(e)},
            "id": request.get("id") if 'request' in locals() else None,
        }
        sys.stdout.write(json.dumps(err) + "\n")
        sys.stdout.flush()
        sys.stderr.write(f"[SERVER ERROR] {e}\n")
    return True


if __name__ == "__main__":
    try:
        while handle_mcp_request():
            pass
    except KeyboardInterrupt:
        sys.exit(0)
