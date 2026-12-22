import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium", app_title="Drone Log Analyzer")


@app.cell
def _():
    import functools
    import hashlib
    import json
    import os
    import pickle
    import re
    from datetime import datetime, timezone
    from pathlib import Path

    import marimo as mo
    import numpy as np
    import pandas as pd
    import plotly.graph_objects as go
    import plotly.io as _pio
    from plotly.subplots import make_subplots
    from pyulog import ULog

    # Matplotlib-like look for every Plotly figure: boxed axes, outward ticks, a faint grid, the tab10
    # colour cycle and DejaVu Sans (matplotlib's default font). "matplotlib" is the classic white style,
    # "matplotlib_dark" mirrors plt.style.use("dark_background").
    def _mpl_template(bg, fg, grid, pane, legend_bg, legend_border):
        axis = dict(
            showline=True, linecolor=fg, linewidth=1, mirror=True,
            ticks="outside", tickcolor=fg, ticklen=5, tickwidth=1,
            showgrid=True, gridcolor=grid, gridwidth=0.8, zeroline=False,
            title=dict(standoff=8), automargin=True,
        )
        scene_axis = dict(
            showbackground=True, backgroundcolor=pane, gridcolor=grid, showline=True, linecolor=fg,
            ticks="outside", tickcolor=fg, zeroline=False,
        )
        t = go.layout.Template(_pio.templates["simple_white"])
        t.layout.update(
            font=dict(family="DejaVu Sans, Verdana, Arial, sans-serif", size=12, color=fg),
            title=dict(font=dict(size=14, color=fg), x=0.5, xanchor="center"),
            paper_bgcolor=bg, plot_bgcolor=bg,
            colorway=["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                      "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"],
            xaxis=axis, yaxis=axis,
            scene=dict(xaxis=scene_axis, yaxis=scene_axis, zaxis=scene_axis),
            legend=dict(bgcolor=legend_bg, bordercolor=legend_border, borderwidth=1, font=dict(size=11, color=fg)),
            hoverlabel=dict(bgcolor=bg, bordercolor=fg, font=dict(color=fg)),
            coloraxis=dict(colorbar=dict(outlinecolor=fg, outlinewidth=1, ticks="outside")),
        )
        return t

    _pio.templates["matplotlib"] = _mpl_template(
        bg="white", fg="black", grid="#e6e6e6", pane="#f2f2f2",
        legend_bg="rgba(255, 255, 255, 0.85)", legend_border="#cccccc")
    _pio.templates["matplotlib_dark"] = _mpl_template(
        bg="black", fg="white", grid="#333333", pane="#141414",
        legend_bg="rgba(0, 0, 0, 0.85)", legend_border="#555555")
    _pio.templates.default = "matplotlib"
    return (
        Path,
        ULog,
        datetime,
        functools,
        go,
        hashlib,
        json,
        make_subplots,
        mo,
        np,
        os,
        pd,
        pickle,
        re,
        timezone,
    )


@app.cell
def _(Path, ULog, np, pd, re):
    # ---- ArduPilot DataFlash (.bin) logs ------------------------------------------
    # Every DataFlash message type becomes its own topic under its ArduPilot name (ATT, GPS, XKF1, RCIN, ...), split
    # per instance like PX4 ('GPS', 'GPS_1', ...). The PX4 topics the rest of the notebook reads (vehicle_local_position,
    # vehicle_attitude, battery_status, vehicle_status, ...) are then rebuilt from them, so every view works unchanged.
    DATAFLASH_HEADER = b"\xa3\x95"
    _FMT_TYPE, _FMT_LEN = 128, 89

    # DataFlash format characters: (numpy dtype, scale applied to the stored value)
    _DF_TYPES = {
        "b": ("i1", 1), "B": ("u1", 1), "h": ("<i2", 1), "H": ("<u2", 1), "i": ("<i4", 1), "I": ("<u4", 1),
        "q": ("<i8", 1), "Q": ("<u8", 1), "f": ("<f4", 1), "d": ("<f8", 1), "M": ("u1", 1),
        "c": ("<i2", 0.01), "C": ("<u2", 0.01), "e": ("<i4", 0.01), "E": ("<u4", 0.01), "L": ("<i4", 1e-7),
        "n": ("S4", None), "N": ("S16", None), "Z": ("S64", None), "a": (("<i2", (32,)), 1),
    }

    # MODE numbers per vehicle (ArduPilot's mode enums)
    _AP_MODES = {
        "Copter": {0: "Stabilize", 1: "Acro", 2: "AltHold", 3: "Auto", 4: "Guided", 5: "Loiter", 6: "RTL", 7: "Circle",
                   9: "Land", 11: "Drift", 13: "Sport", 14: "Flip", 15: "AutoTune", 16: "PosHold", 17: "Brake",
                   18: "Throw", 19: "Avoid ADSB", 20: "Guided NoGPS", 21: "Smart RTL", 22: "FlowHold", 23: "Follow",
                   24: "ZigZag", 25: "SystemID", 26: "Heli Autorotate", 27: "Auto RTL", 28: "Turtle"},
        "Plane": {0: "Manual", 1: "Circle", 2: "Stabilize", 3: "Training", 4: "Acro", 5: "FBWA", 6: "FBWB",
                  7: "Cruise", 8: "Autotune", 10: "Auto", 11: "RTL", 12: "Loiter", 13: "Takeoff", 14: "Avoid ADSB",
                  15: "Guided", 17: "QStabilize", 18: "QHover", 19: "QLoiter", 20: "QLand", 21: "QRTL",
                  22: "QAutotune", 23: "QAcro", 24: "Thermal", 25: "Loiter to QLand", 26: "Autoland"},
        "Rover": {0: "Manual", 1: "Acro", 3: "Steering", 4: "Hold", 5: "Loiter", 6: "Follow", 7: "Simple",
                  8: "Dock", 9: "Circle", 10: "Auto", 11: "RTL", 12: "Smart RTL", 15: "Guided"},
        "Sub": {0: "Stabilize", 1: "Acro", 2: "AltHold", 3: "Auto", 4: "Guided", 7: "Circle", 9: "Surface",
                16: "PosHold", 19: "Manual", 20: "Motor Detect", 21: "SurfTrak"},
    }
    _AP_BUILDS = {1: "Rover", 2: "Copter", 3: "Plane", 7: "Sub", 13: "Copter"}  # VER.BU (APM_BUILD_*)

    # ERR subsystems that are failsafes: ECode != 0 while active, 0 once cleared
    _AP_FAILSAFES = {5: "radio", 6: "battery", 7: "gps", 8: "gcs", 9: "fence", 16: "ekf_variance", 17: "ekf_inav",
                     20: "adsb", 23: "terrain", 26: "sensors", 27: "leak", 29: "vibration", 31: "dead_reckoning"}

    def is_dataflash(path):
        """True if the file starts with a DataFlash FMT message (firmware images and other .bin files don't)."""
        try:
            with open(path, "rb") as fh:
                return fh.read(3) == DATAFLASH_HEADER + bytes([_FMT_TYPE])
        except OSError:
            return False

    def _text(b):
        return b.split(b"\0", 1)[0].decode("latin-1").strip()

    def _scan(data):
        """({type: (name, format, columns, length)}, {type: [byte offsets]}) for every message in the log.
        Corrupt stretches are skipped by searching for the next message header."""
        n, lengths = len(data), [0] * 256
        lengths[_FMT_TYPE] = _FMT_LEN
        formats, offsets = {}, [[] for _ in range(256)]
        pos = 0
        while pos + 3 <= n:
            if data[pos] != 0xA3 or data[pos + 1] != 0x95:
                pos = data.find(DATAFLASH_HEADER, pos + 1)
                if pos < 0:
                    break
                continue
            t = data[pos + 2]
            length = lengths[t]
            end = pos + length
            # Unknown type, truncated, or not followed by another message (a corrupt length or type byte): resync
            if length == 0 or end > n or (end + 2 <= n and (data[end] != 0xA3 or data[end + 1] != 0x95)):
                pos += 1
                continue
            if t == _FMT_TYPE:
                ft, fl = data[pos + 3], data[pos + 4]
                formats[ft] = (_text(data[pos + 5:pos + 9]), _text(data[pos + 9:pos + 25]),
                               _text(data[pos + 25:pos + 89]).split(","), fl)
                lengths[ft] = fl
            offsets[t].append(pos)
            pos = end
        return formats, offsets

    def _decode(data, fmt, cols, length, offs):
        """{column: array} for every message of one type (scaled, strings as bytes), or None if FMT is inconsistent."""
        names, fields = [], []
        for ch, col in zip(fmt, cols):
            if ch not in _DF_TYPES:
                return None
            while col in names:
                col += "_"
            names.append(col)
            fields.append((col, _DF_TYPES[ch][0]))
        dtype = np.dtype(fields)
        if dtype.itemsize != length - 3:
            return None
        rows = np.frombuffer(b"".join([data[o + 3:o + length] for o in offs]), dtype=dtype)
        out = {}
        for ch, col in zip(fmt, names):
            scale = _DF_TYPES[ch][1]
            v = rows[col]
            if scale is None:
                out[col] = v
            elif ch == "a":
                for i in range(v.shape[1]):
                    out[f"{col}[{i}]"] = v[:, i]
            else:
                out[col] = v * scale if scale != 1 else v.copy()
        return out

    def _ll_to_ne(lat, lon, lat0, lon0):
        """North/east metres of lat/lon from a reference point (flat earth, fine over a flight's few km)."""
        r = 6_371_000.0
        return np.radians(lat - lat0) * r, np.radians(lon - lon0) * r * np.cos(np.radians(lat0))

    def _states(t, columns, t0, t1):
        """Step-wise state frame: rows at each event time t plus the log start and end, values carried forward."""
        df = pd.DataFrame(columns, index=pd.Index(t, name="timestamp_seconds"))
        df = df[~df.index.duplicated(keep="last")]
        df = df.reindex(df.index.union([t0, t1])).sort_index().ffill().bfill()
        df.index.name = "timestamp_seconds"
        return df

    def _px4_topics(raw, t0, t1, vehicle):
        """PX4-named topics rebuilt from ArduPilot messages (only the ones the log has data for)."""
        out = {}

        def get(name, *cols):
            df = raw.get(name)
            return df if df is not None and not df.empty and set(cols).issubset(df.columns) else None

        if (att := get("ATT", "Roll", "Pitch", "Yaw")) is not None:
            r, p, y = (np.radians(att[c].astype(float)) / 2 for c in ("Roll", "Pitch", "Yaw"))
            cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
            out["vehicle_attitude"] = pd.DataFrame({
                "q[0]": cr * cp * cy + sr * sp * sy, "q[1]": sr * cp * cy - cr * sp * sy,
                "q[2]": cr * sp * cy + sr * cp * sy, "q[3]": cr * cp * sy - sr * sp * cy,
            }, index=att.index)

        # EKF origin (ORGN type 0) and home (type 1). Type is ORGN's instance field, so they're split into ORGN / ORGN_1
        parts = [df for n, df in raw.items() if (n == "ORGN" or n.startswith("ORGN_")) and {"Type", "Lat", "Lng", "Alt"}.issubset(df.columns)]
        orgn = pd.concat(parts).sort_index() if parts else None
        origin = home = None
        if orgn is not None:
            o = orgn[(orgn["Lat"] != 0) | (orgn["Lng"] != 0)]
            origin = o[o["Type"] == 0].iloc[-1] if (o["Type"] == 0).any() else None
            home = o[o["Type"] == 1].iloc[-1] if (o["Type"] == 1).any() else None

        pos = get("POS", "Lat", "Lng", "Alt")
        if pos is not None:
            pos = pos[(pos["Lat"] != 0) | (pos["Lng"] != 0)]
            out["vehicle_global_position"] = pd.DataFrame(
                {"lat": pos["Lat"].astype(float), "lon": pos["Lng"].astype(float), "alt": pos["Alt"].astype(float)},
                index=pos.index)

        ekf = next((df for df in (get(n, "PN", "PE", "PD", "VN", "VE", "VD", "Yaw") for n in ("XKF1", "NKF1"))
                    if df is not None), None)
        if ekf is not None:
            lpos = pd.DataFrame({
                "x": ekf["PN"], "y": ekf["PE"], "z": ekf["PD"], "vx": ekf["VN"], "vy": ekf["VE"], "vz": ekf["VD"],
                "heading": np.radians((ekf["Yaw"].astype(float) + 180) % 360 - 180),
            }, index=ekf.index).astype(float)
        elif pos is not None and len(pos) > 1:  # no EKF messages: local position from the global one
            origin = pos.iloc[0]
            north, east = _ll_to_ne(pos["Lat"], pos["Lng"], origin["Lat"], origin["Lng"])
            t = pos.index.to_numpy(dtype=float)
            lpos = pd.DataFrame({"x": north, "y": east, "z": -(pos["Alt"] - origin["Alt"])}, index=pos.index).astype(float)
            for c, v in (("vx", "x"), ("vy", "y"), ("vz", "z")):
                lpos[c] = np.gradient(lpos[v].to_numpy(), t)
            if "vehicle_attitude" in out:
                yaw = np.radians(att["Yaw"].astype(float))
                lpos["heading"] = np.interp(t, att.index.to_numpy(dtype=float), np.unwrap(yaw))
                lpos["heading"] = (lpos["heading"] + np.pi) % (2 * np.pi) - np.pi
        else:
            lpos = None
        if lpos is not None:
            out["vehicle_local_position"] = lpos

        if home is not None:
            h = {"lat": home["Lat"], "lon": home["Lng"], "alt": home["Alt"]}
            if origin is not None:
                n_, e_ = _ll_to_ne(home["Lat"], home["Lng"], origin["Lat"], origin["Lng"])
                h.update(x=n_, y=e_, z=-(home["Alt"] - origin["Alt"]))
            out["home_position"] = pd.DataFrame([h], index=pd.Index([home.name], name="timestamp_seconds")).astype(float)

        if (gps := get("GPS", "Lat", "Lng", "Alt")) is not None:
            g = pd.DataFrame({"latitude_deg": gps["Lat"], "longitude_deg": gps["Lng"], "altitude_msl_m": gps["Alt"]},
                             index=gps.index).astype(float)
            for src, dst in (("Status", "fix_type"), ("NSats", "satellites_used"), ("HDop", "hdop"), ("Spd", "vel_m_s")):
                if src in gps.columns:
                    g[dst] = gps[src].astype(float)
            if {"GWk", "GMS"}.issubset(gps.columns):
                # GPS week + ms of week -> Unix time (GPS epoch 1980-01-06, 18 leap seconds since)
                wk, ms = gps["GWk"].astype(float), gps["GMS"].astype(float)
                g["time_utc_usec"] = np.where(wk > 0, (315_964_800 + wk * 604_800 + ms / 1000 - 18) * 1e6, 0)
            out["vehicle_gps_position"] = g

        if (bat := get("BAT", "Volt", "Curr")) is not None:
            b = pd.DataFrame({"voltage_v": bat["Volt"], "current_a": bat["Curr"]}, index=bat.index).astype(float)
            if "CurrTot" in bat.columns:
                # ArduPilot 4.x logs consumed charge in Ah; older logs in mAh
                b["discharged_mah"] = bat["CurrTot"].astype(float) * (1000 if bat.attrs.get("units", {}).get("CurrTot") == "Ah" else 1)
            if "RemPct" in bat.columns:
                b["remaining"] = bat["RemPct"].astype(float) / 100
            if "Temp" in bat.columns:
                b["temperature"] = bat["Temp"].astype(float)
            out["battery_status"] = b

        # Barometers: BARO (first instance) as vehicle_air_data, and every instance as sensor_baro[n]. ArduPilot's
        # Alt is relative to where the baro was calibrated; AltAMSL (4.5+) is above sea level.
        if (baro := get("BARO", "Press")) is not None:
            alt_col = next((c for c in ("AltAMSL", "Alt") if c in baro.columns), None)
            ad = {"baro_pressure_pa": baro["Press"].astype(float)}
            if alt_col:
                ad["baro_alt_meter"] = baro[alt_col].astype(float)
            if "Temp" in baro.columns:
                ad["ambient_temperature"] = baro["Temp"].astype(float)
            out["vehicle_air_data"] = pd.DataFrame(ad, index=baro.index)
        for n, df in raw.items():
            m = re.fullmatch(r"BARO(?:_(\d+))?", n)
            if m and not df.empty and "Press" in df.columns:
                i = int(m.group(1) or 0)
                sb = pd.DataFrame({"pressure": df["Press"].astype(float)}, index=df.index)
                if "Temp" in df.columns:
                    sb["temperature"] = df["Temp"].astype(float)
                out["sensor_baro" if i == 0 else f"sensor_baro[{i}]"] = sb

        if (rcin := get("RCIN", "C1")) is not None:
            rc = pd.DataFrame({f"values[{i - 1}]": rcin[f"C{i}"].astype(float)
                               for i in range(1, 17) if f"C{i}" in rcin.columns}, index=rcin.index)
            if (rssi := get("RSSI", "RXRSSI")) is not None:
                t_rc = rc.index.to_numpy(dtype=float)
                t_rs = rssi.index.to_numpy(dtype=float)
                i = np.clip(np.searchsorted(t_rs, t_rc, "right") - 1, 0, len(t_rs) - 1)
                rc["rssi"] = rssi["RXRSSI"].astype(float).to_numpy()[i] * 100  # 0-1 -> %, like PX4
                if "RXLQ" in rssi.columns:
                    rc["link_quality"] = rssi["RXLQ"].astype(float).to_numpy()[i]
            out["input_rc"] = rc

        if (rad := get("RAD", "RSSI")) is not None:
            names = {"RSSI": "rssi", "RemRSSI": "remote_rssi", "TxBuf": "txbuf", "Noise": "noise",
                     "RemNoise": "remote_noise", "RxErrors": "rxerrors", "Fixed": "fix"}
            out["radio_status"] = rad[[c for c in names if c in rad.columns]].rename(columns=names).astype(float)

        # Armed state: ARM messages (4.1+), else ARMED / DISARMED events
        if (arm := get("ARM", "ArmState")) is not None:
            t, armed = arm.index.to_numpy(dtype=float), (arm["ArmState"] > 0).astype(float).to_numpy()
        elif (ev := get("EV", "Id")) is not None and ev["Id"].isin([10, 11]).any():
            ev = ev[ev["Id"].isin([10, 11])]
            t, armed = ev.index.to_numpy(dtype=float), (ev["Id"] == 10).astype(float).to_numpy()
        else:
            t = None
        if t is not None:
            # Before the first record the vehicle was in the opposite state
            first = np.array([1.0 - armed[0]])
            out["actuator_armed"] = _states(np.concatenate([[t0], t]), {"armed": np.concatenate([first, armed])}, t0, t1)

        # vehicle_status: flight mode (MODE) + failsafe flag (ERR), failsafe_flags: which failsafes are active
        mode = get("MODE", "Mode")
        err = get("ERR", "Subsys", "ECode")
        if err is not None:
            err = err[err["Subsys"].isin(list(_AP_FAILSAFES))]
        events = {}
        if mode is not None:
            events["nav_state"] = mode["Mode"].astype(float)
        if err is not None and not err.empty:
            for sub, name in _AP_FAILSAFES.items():
                e = err[err["Subsys"] == sub]
                if not e.empty:
                    events[name] = (e["ECode"] != 0).astype(float)
        if events:
            frame = pd.concat({k: v[~v.index.duplicated(keep="last")] for k, v in events.items()}, axis=1).sort_index()
            fs_cols = [c for c in frame.columns if c != "nav_state"]
            frame[fs_cols] = frame[fs_cols].ffill().fillna(0)
            frame = _states(frame.index.to_numpy(dtype=float), {c: frame[c].to_numpy() for c in frame.columns}, t0, t1)
            status = pd.DataFrame(index=frame.index)
            if "nav_state" in frame.columns:
                status["nav_state"] = frame["nav_state"]
                status.attrs["nav_state_names"] = _AP_MODES.get(vehicle, {})
            status["failsafe"] = frame[fs_cols].max(axis=1) if fs_cols else 0.0
            out["vehicle_status"] = status
            if fs_cols:
                out["failsafe_flags"] = frame[fs_cols].astype("uint8")
        return out

    def load_dataflash(path):
        """(ULog-like object, {topic: DataFrame}) for an ArduPilot DataFlash .bin log.

        The ULog object is a pyulog ULog carrying the log's start/end time, MSG text messages, parameters and
        firmware info, so code written for PX4 logs reads it the same way; it has no data_list."""
        data = Path(path).read_bytes()
        formats, offsets = _scan(data)
        tables, units = {}, {}
        for t, (name, fmt, cols, length) in formats.items():
            if t == _FMT_TYPE or not offsets[t]:
                continue
            decoded = _decode(data, fmt, cols, length, offsets[t])
            if decoded is not None:
                tables[name] = (t, cols, decoded)
        del data

        # FMTU: per-field unit ids ('#' marks the instance field), UNIT: unit id -> label
        unit_labels = {}
        if "UNIT" in tables:
            u = tables["UNIT"][2]
            unit_labels = {chr(int(i)): _text(lbl) for i, lbl in zip(u["Id"], u["Label"])}
        if "FMTU" in tables:
            fu = tables["FMTU"][2]
            units = {int(ft): _text(ids) for ft, ids in zip(fu["FmtType"], fu["UnitIds"])}

        def times_us(cols):
            if "TimeUS" in cols:
                return cols["TimeUS"].astype("int64")
            if "TimeMS" in cols:
                return cols["TimeMS"].astype("int64") * 1000
            return None

        def plausible(us):
            # A corrupt message can carry any timestamp: keep 0 .. 100 days of uptime
            return (us >= 0) & (us < 100 * 86_400 * 1_000_000)

        stamped = [times_us(cols) for _, _, cols in tables.values()]
        stamped = [s[plausible(s)] for s in stamped if s is not None]
        stamped = [s for s in stamped if len(s)]
        start_us = int(min(s.min() for s in stamped)) if stamped else 0
        last_us = int(max(s.max() for s in stamped)) if stamped else 0

        raw = {}
        for name, (t, fields, cols) in tables.items():
            us = times_us(cols)
            if us is None or name in ("FMT", "FMTU", "UNIT", "MULT", "PARM", "MSG"):
                continue
            keep = plausible(us)
            if not keep.any():
                continue
            numeric = {c: v[keep] for c, v in cols.items() if v.dtype.kind != "S" and c not in ("TimeUS", "TimeMS")}
            us = us[keep]
            df = pd.DataFrame({"timestamp": us, **numeric})
            df.index = pd.Index((us - start_us) / 1e6, name="timestamp_seconds")
            df = df.sort_index(kind="stable")
            unit_ids = units.get(t, "")
            field_units = {c: unit_labels.get(u, u) for c, u in zip(fields, unit_ids) if c in df.columns}
            df.attrs["units"] = field_units
            # Instance field: FMTU '#' unit, else the usual instance column names
            inst = next((c for c, u in zip(fields, unit_ids) if u == "#"), None)
            if inst is None:
                inst = next((c for c in ("I", "Instance", "Inst") if c in df.columns), None)
                if inst is None and name[:2] in ("XK", "NK") and "C" in df.columns:
                    inst = "C"
            if inst is not None and inst in df.columns and df[inst].nunique() > 1:
                for i, part in df.groupby(inst, sort=True):
                    part.attrs["units"] = field_units
                    raw[name if i == df[inst].min() else f"{name}_{int(i)}"] = part
            else:
                raw[name] = df

        # Text, parameters and firmware info for the ULog-like object
        def stamp(cols, n):
            us = times_us(cols)
            return us if us is not None else np.full(n, start_us, dtype="int64")

        messages = []
        if "MSG" in tables:
            m = tables["MSG"][2]
            for ts, txt in zip(stamp(m, len(m["Message"])), m["Message"]):
                msg = ULog.MessageLogging.__new__(ULog.MessageLogging)
                msg.log_level, msg.timestamp, msg.message = ord("6"), int(ts), _text(txt)  # DataFlash has no severity
                messages.append(msg)
        initial, changed, current = {}, [], {}
        if "PARM" in tables:
            p = tables["PARM"][2]
            for ts, nm, val in zip(stamp(p, len(p["Name"])), p["Name"], p["Value"]):
                nm, val = _text(nm), float(val)
                if nm not in initial:  # the boot-time dump
                    initial[nm] = val
                elif val != current[nm]:
                    changed.append((int(ts), nm, val))
                current[nm] = val

        vehicle = None
        info = {"log_format": "ArduPilot DataFlash"}
        if "VER" in tables:
            v = tables["VER"][2]
            if "BU" in v:
                vehicle = _AP_BUILDS.get(int(v["BU"][0]))
            if "FWS" in v:
                info["ver_sw"] = _text(v["FWS"][0])
            if "GH" in v:
                info["ver_sw_git"] = f"{int(v['GH'][0]):08x}"
            if "BT" in v:
                info["ver_hw_board_type"] = int(v["BT"][0])
        # Older logs have no VER: the firmware banner ("ArduCopter V4.5.7 (...)") names the vehicle
        for msg in messages:
            text = msg.message.lower()
            key = next((k for k in ("Copter", "Plane", "Rover", "Sub")
                        if text.startswith((f"ardu{k.lower()}", f"apm:{k.lower()}", f"apm{k.lower()}"))), None)
            if key is not None:
                vehicle = vehicle or key
                info.setdefault("ver_sw", msg.message)
                break
        info["sys_name"] = f"Ardu{vehicle}" if vehicle else "ArduPilot"

        topics = {**raw, **_px4_topics(raw, 0.0, (last_us - start_us) / 1e6, vehicle)}

        log = ULog.__new__(ULog)
        log.__dict__.update(
            _debug=False, _file_corrupt=False, _start_timestamp=start_us, _last_timestamp=last_us,
            _msg_info_dict=info, _msg_info_dict_types={}, _msg_info_multiple_dict={},
            _msg_info_multiple_dict_types={}, _initial_parameters=initial, _default_parameters={},
            _changed_parameters=changed, _message_formats={}, _logged_messages=messages,
            _logged_messages_tagged={}, _dropouts=[], _data_list=[], _subscriptions={},
            _filtered_message_ids=set(), _missing_message_ids=set(), _file_version=0,
            _compat_flags=[0] * 8, _incompat_flags=[0] * 8, _appended_offsets=[], _has_sync=True,
            _sync_seq_cnt=0,
        )
        return log, topics

    return is_dataflash, load_dataflash


@app.cell
def _(Path, ULog, functools, hashlib, load_dataflash, mo, os, pd, pickle):
    def topics_of(ulog):
        """{topic: DataFrame} for a parsed ULog, indexed by seconds since the log start.
        Every instance is kept: instance 0 as '<topic>', instance n > 0 as '<topic>[n]' (e.g. actuator_outputs[1],
        or telemetry_status[1] for the second MAVLink link)."""
        topics = {}
        for data in ulog.data_list:
            df = pd.DataFrame(data.data)
            if "timestamp" in df.columns:
                # Zero to the log start so every topic shares one time base. Cast to int64 first:
                # some samples predate start_timestamp and would wrap around as uint64.
                df["timestamp_seconds"] = (df["timestamp"].astype("int64") - int(ulog.start_timestamp)) / 1e6
                df = df.set_index("timestamp_seconds").sort_index()
            topics[data.name if data.multi_id == 0 else f"{data.name}[{data.multi_id}]"] = df
        return topics

    # Parsed logs are also saved to disk, so reopening a log (even after a restart) skips the slow parse.
    # Bump the version whenever topics_of changes what it produces. Delete the folder any time to clear it.
    ULOG_CACHE_DIR = mo.notebook_dir() / "__marimo__" / "drone_ulog_cache"
    ULOG_CACHE_VERSION = 2
    ULOG_CACHE_MAX_BYTES = 3e9  # the least recently opened logs are removed beyond this

    def _cache_file(path, mtime, size):
        key = hashlib.sha1(f"{path}|{mtime}|{size}|v{ULOG_CACHE_VERSION}".encode()).hexdigest()[:16]
        return ULOG_CACHE_DIR / f"{Path(path).stem}_{key}.pkl"

    def _prune_cache(keep):
        files = sorted(ULOG_CACHE_DIR.glob("*.pkl"), key=lambda f: f.stat().st_mtime, reverse=True)
        total = 0
        for f in files:
            total += f.stat().st_size
            if total > ULOG_CACHE_MAX_BYTES and f != keep:
                f.unlink(missing_ok=True)

    @functools.lru_cache(maxsize=4)
    def _load_cached(path: str, mtime: float, size: int):
        cache = _cache_file(path, mtime, size)
        if cache.exists():
            try:
                with open(cache, "rb") as fh:
                    loaded = pickle.load(fh)
                os.utime(cache)  # mark as recently used for pruning
                return loaded
            except Exception:  # unreadable or from an incompatible version: parse again
                cache.unlink(missing_ok=True)
        if Path(path).suffix.lower() == ".bin":  # ArduPilot DataFlash log
            ulog, topics = load_dataflash(path)
        else:
            ulog = ULog(path)
            topics = topics_of(ulog)
            # The DataFrames hold their own copy of every message, so drop the parser's to halve memory use
            ulog._data_list = []
        try:
            ULOG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp")
            with open(tmp, "wb") as fh:
                pickle.dump((ulog, topics), fh, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, cache)
            _prune_cache(keep=cache)
        except OSError:  # e.g. disk full: the cache is only a speed-up
            pass
        return ulog, topics

    def load_ulog(path):
        """(ULog, {topic: DataFrame}) for a PX4 .ulg or ArduPilot .bin file, cached per path + modification time.
        The ULog keeps its metadata (parameters, messages, ...) but not its data_list: use the DataFrames.
        The returned frames are shared by the cache, so treat them as read-only."""
        p = Path(path).resolve()
        st = p.stat()
        return _load_cached(str(p), st.st_mtime, st.st_size)

    return load_ulog, topics_of


@app.cell
def _(np, pd, re):
    def wrap180(a):
        """Wrap degrees to [-180, 180)."""
        return (a + 180) % 360 - 180

    def nearest_pos(index_values, t):
        """Integer position of the sample in a sorted time array nearest to time t."""
        i = int(np.clip(np.searchsorted(index_values, t), 1, max(1, len(index_values) - 1)))
        if len(index_values) < 2:
            return 0
        return i - 1 if abs(t - index_values[i - 1]) <= abs(index_values[i] - t) else i

    def nearest_align(series, target_index):
        """Resample a time-indexed Series onto another time index (nearest sample)."""
        src = series.dropna()
        st, sv = src.index.to_numpy(), src.to_numpy()
        tt = np.asarray(target_index, dtype=float)
        if len(st) == 0:
            return pd.Series(np.nan, index=target_index)
        if len(st) == 1:
            return pd.Series(sv[0], index=target_index)
        i = np.clip(np.searchsorted(st, tt), 1, len(st) - 1)
        i = i - ((tt - st[i - 1]) <= (st[i] - tt))
        return pd.Series(sv[i], index=target_index)

    def home_ned(dfs):
        """Home point (x, y, z) in local NED metres: home_position, else the first local position fix."""
        home = dfs.get("home_position")
        if home is not None and {"x", "y", "z"}.issubset(home.columns):
            valid = home[["x", "y", "z"]].dropna()
            if not valid.empty:
                return valid.iloc[-1].to_numpy()
        return dfs["vehicle_local_position"][["x", "y", "z"]].dropna().iloc[0].to_numpy()

    # ---- Built-in derived topics -------------------------------------------------
    # Each builder takes the topic dict (including earlier derived topics) and
    # returns a DataFrame or None. Add a new one here and register it in
    # DERIVED_TOPICS with a 'derived_' prefix.

    def _has(dfs, topic, cols):
        return topic in dfs and set(cols).issubset(dfs[topic].columns)

    def build_home_distance(dfs):
        if not _has(dfs, "vehicle_local_position", ["x", "y", "z"]):
            return None
        lpos = dfs["vehicle_local_position"]
        hx, hy, hz = home_ned(dfs)
        dx, dy = lpos["x"] - hx, lpos["y"] - hy
        horiz = np.hypot(dx, dy)
        vert = -(lpos["z"] - hz)  # NED z is down: flip for height above home
        return pd.DataFrame({
            "north_m": dx,
            "east_m": dy,
            "height_m": vert,
            "horizontal_m": horiz,
            "distance_3d_m": np.hypot(horiz, vert),
        }, index=lpos.index)

    def build_home_yaw(dfs):
        if not _has(dfs, "vehicle_local_position", ["heading"]) or "derived_home_distance" not in dfs:
            return None
        lpos, dist = dfs["vehicle_local_position"], dfs["derived_home_distance"]
        heading = np.degrees(lpos["heading"])
        bearing_from_home = np.degrees(np.arctan2(dist["east_m"], dist["north_m"]))
        bearing_to_home = wrap180(bearing_from_home + 180)
        cols = {
            "heading_deg": wrap180(heading),
            "bearing_from_home_deg": bearing_from_home,
            "bearing_to_home_deg": bearing_to_home,
            # 0 = nose pointing at home, +ve = home is to the right
            "yaw_to_home_deg": wrap180(bearing_to_home - heading),
        }
        home = dfs.get("home_position")
        if home is not None and "yaw" in home.columns and home["yaw"].notna().any():
            home_yaw = np.degrees(home["yaw"].dropna().iloc[-1])
            # Unwrapped so it stays continuous through ±180 (can exceed ±180 after full turns)
            cols["yaw_rel_home_yaw_deg"] = np.unwrap(wrap180(heading - home_yaw).to_numpy(), period=360)
        out = pd.DataFrame(cols, index=lpos.index)
        # Bearings are meaningless right on top of home
        out.loc[dist["horizontal_m"] < 1.0, ["bearing_from_home_deg", "bearing_to_home_deg", "yaw_to_home_deg"]] = np.nan
        return out

    def build_speed(dfs):
        if not _has(dfs, "vehicle_local_position", ["vx", "vy", "vz"]):
            return None
        lpos = dfs["vehicle_local_position"]
        ground = np.hypot(lpos["vx"], lpos["vy"])
        return pd.DataFrame({
            "ground_speed_m_s": ground,
            "ground_speed_kmh": ground * 3.6,
            "speed_3d_m_s": np.sqrt(ground**2 + lpos["vz"] ** 2),
            "climb_rate_m_s": -lpos["vz"],
        }, index=lpos.index)

    def quat_euler(df, prefix):
        """Roll, pitch, yaw and tilt (degrees) from the quaternion columns {prefix}[0..3] (w, x, y, z; body to NED)."""
        q0, q1, q2, q3 = (df[f"{prefix}[{i}]"] for i in range(4))
        return pd.DataFrame({
            "roll_deg": np.degrees(np.arctan2(2 * (q0 * q1 + q2 * q3), 1 - 2 * (q1**2 + q2**2))),
            "pitch_deg": np.degrees(np.arcsin(np.clip(2 * (q0 * q2 - q3 * q1), -1, 1))),
            "yaw_deg": np.degrees(np.arctan2(2 * (q0 * q3 + q1 * q2), 1 - 2 * (q2**2 + q3**2))),
            # Angle between the body z axis and vertical
            "tilt_deg": np.degrees(np.arccos(np.clip(1 - 2 * (q1**2 + q2**2), -1, 1))),
        }, index=df.index)

    def build_attitude(dfs):
        if not _has(dfs, "vehicle_attitude", [f"q[{i}]" for i in range(4)]):
            return None
        return quat_euler(dfs["vehicle_attitude"], "q")

    def build_attitude_setpoint(dfs):
        # PX4 names the setpoint quaternion q_d; older or custom logs may use q. Kept on the setpoint's own
        # timestamps: it's only published while an attitude controller runs, so gaps stay gaps.
        sp = dfs.get("vehicle_attitude_setpoint")
        prefix = next((p for p in ("q_d", "q")
                       if _has(dfs, "vehicle_attitude_setpoint", [f"{p}[{i}]" for i in range(4)])), None)
        if prefix is None:
            return None
        out = quat_euler(sp, prefix)
        # How fast the setpoint moves (deg/s): big tracking errors right after a fast change are expected lag
        t = out.index.to_numpy(dtype=float)
        for axis in ("roll", "pitch", "yaw", "tilt"):
            v = out[f"{axis}_deg"].to_numpy(dtype=float)
            if axis == "yaw":
                v = np.unwrap(v, period=360)
            out[f"{axis}_sp_rate_dps"] = np.gradient(v, t) if len(t) > 1 else np.nan
        att = dfs.get("derived_attitude")
        if att is not None and not att.empty:
            # Tracking error = setpoint - actual, with the actual attitude sampled at each setpoint time
            for axis in ("roll", "pitch", "yaw", "tilt"):
                err = out[f"{axis}_deg"] - nearest_align(att[f"{axis}_deg"], out.index)
                out[f"{axis}_err_deg"] = wrap180(err) if axis == "yaw" else err  # yaw: shortest way round ±180
        return out

    def build_battery(dfs):
        if not _has(dfs, "battery_status", ["voltage_v", "current_a"]):
            return None
        bat = dfs["battery_status"]
        power = (bat["voltage_v"] * bat["current_a"]).clip(lower=0)
        t = bat.index.to_numpy()
        p = power.fillna(0).to_numpy()
        energy_wh = np.concatenate([[0], np.cumsum(np.diff(t) * (p[1:] + p[:-1]) / 2)]) / 3600
        out = pd.DataFrame({"power_w": power, "energy_used_wh": energy_wh}, index=bat.index)
        if "cell_count" in bat.columns:
            cells = bat["cell_count"].where(bat["cell_count"] > 0)
            out["avg_cell_v"] = bat["voltage_v"] / cells
        return out

    def telemetry_links(dfs):
        """{MAVLink instance: telemetry_status DataFrame} for every logged link."""
        return {
            0 if name == "telemetry_status" else int(name[len("telemetry_status["):-1]): df
            for name, df in sorted(dfs.items())
            if name == "telemetry_status" or re.fullmatch(r"telemetry_status\[\d+\]", name)
        }

    def build_gcs_heartbeat(dfs):
        # telemetry_status (~1 Hz per link) flags whether a GCS heartbeat arrived within the link timeout
        links = {i: df for i, df in telemetry_links(dfs).items() if "heartbeat_type_gcs" in df.columns and not df.empty}
        if not links:
            return None
        status = dfs.get("vehicle_status")
        base = status.index if status is not None and not status.empty else max(links.values(), key=len).index
        out = pd.DataFrame({f"link{i}_gcs_heartbeat": nearest_align(df["heartbeat_type_gcs"].astype(float), base)
                            for i, df in links.items()}, index=base)
        out["gcs_heartbeat_any"] = out.max(axis=1)
        if status is not None and "gcs_connection_lost" in status.columns:
            # PX4's own verdict: no GCS heartbeat for COM_DL_LOSS_T seconds
            out["gcs_connection_lost"] = status["gcs_connection_lost"].astype(float)
        return out

    def imu_status_instances(dfs):
        """{IMU instance: vehicle_imu_status DataFrame} for every logged IMU."""
        return {
            0 if name == "vehicle_imu_status" else int(name[len("vehicle_imu_status["):-1]): df
            for name, df in sorted(dfs.items())
            if name == "vehicle_imu_status" or re.fullmatch(r"vehicle_imu_status\[\d+\]", name)
        }

    def build_imu_clipping(dfs, window=2.0):
        # vehicle_imu_status accel_clipping[0..2] / gyro_clipping[0..2] are clip counts since boot, per axis.
        # The rate is the count increase over the trailing `window` seconds, so steps don't make it spiky.
        imus = {i: df for i, df in imu_status_instances(dfs).items() if not df.empty
                and any(f"{s}_clipping[{a}]" in df.columns for s in ("accel", "gyro") for a in range(3))}
        if not imus:
            return None

        def trailing_rate(counts):
            t, c = counts.index.to_numpy(dtype=float), counts.to_numpy(dtype=float)
            j = np.searchsorted(t, t - window, side="left")
            dt = t - t[j]
            with np.errstate(divide="ignore", invalid="ignore"):
                rate = np.where(dt > 0, (c - c[j]) / dt, 0.0)
            return pd.Series(np.clip(rate, 0, None), index=counts.index)  # a counter reset isn't negative clipping

        base = imus[min(imus)].index
        cols = {}
        for i, df in imus.items():
            per_sensor = {}
            for sensor in ("accel", "gyro"):
                axes = [f"{sensor}_clipping[{a}]" for a in range(3) if f"{sensor}_clipping[{a}]" in df.columns]
                if axes:
                    per_sensor[sensor] = df[axes].astype("float64").ffill().fillna(0).sum(axis=1)
            for sensor, counts in per_sensor.items():
                cols[f"imu{i}_{sensor}_clips_total"] = nearest_align(counts, base)
                cols[f"imu{i}_{sensor}_clips_per_s"] = nearest_align(trailing_rate(counts), base)
            cols[f"imu{i}_clips_per_s"] = nearest_align(trailing_rate(sum(per_sensor.values())), base)
        out = pd.DataFrame(cols, index=base)
        # Mean over every logged IMU, including ones that never clip
        out["avg_clips_per_s"] = out[[f"imu{i}_clips_per_s" for i in imus]].mean(axis=1)
        return out

    # PX4 sensor rotations (enum Rotation in src/lib/conversion/rotation.h) as (roll, pitch, yaw) degrees
    _PX4_ROTATIONS = {
        0: (0, 0, 0), 1: (0, 0, 45), 2: (0, 0, 90), 3: (0, 0, 135), 4: (0, 0, 180), 5: (0, 0, 225), 6: (0, 0, 270),
        7: (0, 0, 315), 8: (180, 0, 0), 9: (180, 0, 45), 10: (180, 0, 90), 11: (180, 0, 135), 12: (0, 180, 0),
        13: (180, 0, 225), 14: (180, 0, 270), 15: (180, 0, 315), 16: (90, 0, 0), 17: (90, 0, 45), 18: (90, 0, 90),
        19: (90, 0, 135), 20: (270, 0, 0), 21: (270, 0, 45), 22: (270, 0, 90), 23: (270, 0, 135), 24: (0, 90, 0),
        25: (0, 270, 0), 26: (0, 180, 90), 27: (0, 180, 270), 28: (90, 90, 0), 29: (180, 90, 0), 30: (270, 90, 0),
        31: (90, 180, 0), 32: (270, 180, 0), 33: (90, 270, 0), 34: (180, 270, 0), 35: (270, 270, 0),
        36: (90, 180, 90), 37: (90, 0, 270),
    }

    def _euler_dcm(roll, pitch, yaw):
        """Body-to-world rotation matrix from Euler angles in degrees (Z-Y-X, as PX4's matrix::Dcm(Euler))."""
        r, p, y = np.radians([roll, pitch, yaw])
        rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
        ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
        rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
        return rz @ ry @ rx

    def _mag_calibration(params, device_id):
        """(offset, scale matrix, rotation matrix) for a magnetometer from its CAL_MAGn_* parameters, the same
        correction PX4 applies (rotation @ scale @ (raw - offset)). None if no calibration slot matches."""
        slot = next((n for n in range(4) if params.get(f"CAL_MAG{n}_ID") == device_id and device_id), None)
        if slot is None:
            return None
        p = lambda name, default=0.0: float(params.get(f"CAL_MAG{slot}_{name}", default))
        offset = np.array([p("XOFF"), p("YOFF"), p("ZOFF")])
        xo, yo, zo = p("XODIAG"), p("YODIAG"), p("ZODIAG")
        scale = np.array([[p("XSCALE", 1), xo, yo], [xo, p("YSCALE", 1), zo], [yo, zo, p("ZSCALE", 1)]])
        rot = int(p("ROT", -1))
        if rot < 0:  # internal sensor: follows the flight controller's own mounting
            rot = int(params.get("SENS_BOARD_ROT", 0))
        euler = (p("ROLL"), p("PITCH"), p("YAW")) if rot == 100 else _PX4_ROTATIONS.get(rot)
        if euler is None:
            return None
        level = _euler_dcm(*(float(params.get(f"SENS_BOARD_{a}_OFF", 0.0)) for a in "XYZ"))
        return offset, scale, level @ _euler_dcm(*euler)

    def _tilt_comp_heading(mag_body, roll_deg, pitch_deg, declination_deg):
        """True heading (deg) from body-frame (FRD) field vectors, levelled with roll and pitch."""
        # Level the field: m_level = Ry(pitch) @ Rx(roll) @ m_body. Then m_level = Rz(-heading) @ (H, 0, V).
        r, p = np.radians(roll_deg), np.radians(pitch_deg)
        mx, my, mz = mag_body[:, 0], mag_body[:, 1], mag_body[:, 2]
        hx = np.cos(p) * mx + np.sin(p) * (np.sin(r) * my + np.cos(r) * mz)
        hy = np.cos(r) * my - np.sin(r) * mz
        return wrap180(np.degrees(np.arctan2(-hy, hx)) + declination_deg)

    def build_compass_heading(dfs, params):
        """Heading from each compass on its own (calibrated with its CAL_MAGn_* parameters and tilt-compensated
        with the EKF's roll and pitch), its difference from the EKF heading, and its field strength. A compass
        whose heading drifts from the others, or whose field strength changes with throttle, has interference.
        Also the same for vehicle_magnetometer, the calibrated compass the EKF actually uses."""
        att = dfs.get("derived_attitude")
        if att is None or att.empty:
            return None
        sources = {}
        for name in sorted(n for n in dfs if re.fullmatch(r"sensor_mag(\[\d+\])?", n)):
            mag = dfs[name]
            if mag.empty or not {"x", "y", "z", "device_id"}.issubset(mag.columns):
                continue
            cal = _mag_calibration(params, int(mag["device_id"].iloc[-1]))
            if cal is None:
                continue
            offset, scale, rot = cal
            raw = mag[["x", "y", "z"]].to_numpy(dtype=float)
            inst = 0 if name == "sensor_mag" else int(name[len("sensor_mag["):-1])
            sources[f"mag{inst}"] = pd.DataFrame((rot @ scale @ (raw - offset).T).T, index=mag.index)
        used = dfs.get("vehicle_magnetometer")
        if used is not None and _has(dfs, "vehicle_magnetometer", [f"magnetometer_ga[{i}]" for i in range(3)]):
            sources["ekf_mag"] = pd.DataFrame(used[[f"magnetometer_ga[{i}]" for i in range(3)]].to_numpy(dtype=float),
                                              index=used.index)
        if not sources:
            return None
        decl = float(params.get("EKF2_MAG_DECL", 0.0))
        base = next(iter(sources.values())).index
        cols = {}
        for key, field in sources.items():
            t = field.index
            heading = _tilt_comp_heading(field.to_numpy(), nearest_align(att["roll_deg"], t).to_numpy(),
                                         nearest_align(att["pitch_deg"], t).to_numpy(), decl)
            ekf_yaw = nearest_align(att["yaw_deg"], t).to_numpy()
            cols[f"{key}_heading_deg"] = nearest_align(pd.Series(heading, index=t), base)
            # + = this compass reads clockwise of the EKF heading
            cols[f"{key}_heading_err_deg"] = nearest_align(pd.Series(wrap180(heading - ekf_yaw), index=t), base)
            cols[f"{key}_field_ga"] = nearest_align(pd.Series(np.linalg.norm(field.to_numpy(), axis=1), index=t), base)
        return pd.DataFrame(cols, index=base)

    def build_thrust(dfs, params):
        """Combined thrust of all motors from actuator_motors (each motor's command, 0 = stopped, 1 = full
        thrust, after PX4's mixing), plus the total thrust the controller asked for (vehicle_thrust_setpoint).
        The motor count is CA_ROTOR_COUNT when logged, else every control[i] column that isn't all NaN."""
        motors = dfs.get("actuator_motors")
        if motors is None or motors.empty:
            return None
        cols = [c for c in motors.columns if re.fullmatch(r"control\[\d+\]", c) and motors[c].notna().any()]
        cols.sort(key=lambda c: int(c[8:-1]))
        n = int(params.get("CA_ROTOR_COUNT", 0) or 0)
        if n > 0:
            cols = [c for c in cols if int(c[8:-1]) < n]
        if not cols:
            return None
        m = motors[cols].astype(float)
        out = pd.DataFrame({
            # Mean = share of the drone's maximum total thrust in use (0..1); sum = the same in "motors at full"
            "motor_mean": m.mean(axis=1),
            "motor_sum": m.sum(axis=1, min_count=1),
            "motor_min": m.min(axis=1),
            "motor_max": m.max(axis=1),
            # How far apart the motors are: the share of thrust spent on roll/pitch/yaw control (or imbalance)
            "motor_spread": m.max(axis=1) - m.min(axis=1),
            # Motors at (or within 1% of) full power: the controller has run out of authority
            "motors_saturated": (m >= 0.99).sum(axis=1).astype(float),
        }, index=motors.index)
        sp = dfs.get("vehicle_thrust_setpoint")
        xyz = [f"xyz[{i}]" for i in range(3)]
        if sp is not None and _has(dfs, "vehicle_thrust_setpoint", xyz) and not sp.empty:
            # Normalised (0..1) total thrust demand; z is negative (up) in the body frame, so take the length
            out["thrust_setpoint"] = nearest_align(pd.Series(np.linalg.norm(sp[xyz].to_numpy(dtype=float), axis=1),
                                                             index=sp.index), motors.index)
        return out

    def build_yaw_estimator(dfs):
        """PX4's backup yaw estimator (EKF-GSF, yaw_estimator_status) in degrees. It estimates yaw from GPS velocity
        and the IMU, without the compass, so it shows the heading the compass *should* agree with once moving."""
        gsf = dfs.get("yaw_estimator_status")
        if gsf is None or gsf.empty or "yaw_composite" not in gsf.columns:
            return None
        yaw = np.degrees(gsf["yaw_composite"].astype(float))
        out = pd.DataFrame({"yaw_composite_deg": wrap180(yaw)}, index=gsf.index)
        if "yaw_variance" in gsf.columns:
            out["yaw_composite_std_deg"] = np.degrees(np.sqrt(gsf["yaw_variance"].astype(float).clip(lower=0)))
        if "yaw_composite_valid" in gsf.columns:
            out["yaw_composite_valid"] = gsf["yaw_composite_valid"].astype(float)
        att = dfs.get("derived_attitude")
        if att is not None and not att.empty:
            # + = the GSF yaw is clockwise of the EKF heading
            out["yaw_composite_err_deg"] = wrap180(yaw - nearest_align(att["yaw_deg"], gsf.index))
        return out

    def _baro_altitude(pressure_pa, qnh_hpa=1013.25):
        """Pressure altitude (m) with the standard atmosphere, the same formula PX4 uses for baro_alt_meter."""
        t1, a, r, g = 15 + 273.15, -6.5 / 1000, 287.05, 9.80665
        return (t1 * np.power(np.asarray(pressure_pa, dtype=float) / (qnh_hpa * 100), -a * r / g) - t1) / a

    def build_baro_altitude(dfs, params):
        """Barometric altitude: the baro PX4 uses (vehicle_air_data) and each barometer on its own (sensor_baro,
        corrected with its CAL_BAROn_OFF and converted with SENS_BARO_QNH). Heights are relative to the baro
        altitude when first armed (else the log start), like derived_home_distance's height_m, so the two can be
        compared: baro_vs_ekf_err_m drifting away means baro drift (temperature, prop wash, airspeed) or an EKF
        height problem. A barometer whose height wanders from the others shows up in baro_spread_m."""
        air = dfs.get("vehicle_air_data")
        has_air = air is not None and not air.empty and "baro_alt_meter" in air.columns
        sensors = {}
        for name in sorted(n for n in dfs if re.fullmatch(r"sensor_baro(\[\d+\])?", n)):
            df = dfs[name]
            if df.empty or "pressure" not in df.columns:
                continue
            inst = 0 if name == "sensor_baro" else int(name[len("sensor_baro["):-1])
            dev = int(df["device_id"].iloc[-1]) if "device_id" in df.columns else 0
            slot = next((n for n in range(4) if dev and params.get(f"CAL_BARO{n}_ID") == dev), None)
            offset = float(params.get(f"CAL_BARO{slot}_OFF", 0.0)) if slot is not None else 0.0
            sensors[inst] = df.assign(_alt=_baro_altitude(df["pressure"].astype(float) - offset,
                                                          float(params.get("SENS_BARO_QNH", 1013.25))))
        if not has_air and not sensors:
            return None
        base = air.index if has_air else sensors[min(sensors)].index
        main_alt = air["baro_alt_meter"].astype(float) if has_air else sensors[min(sensors)]["_alt"]

        # Reference time: first arming, else the log start
        t_ref = base[0]
        status = dfs.get("vehicle_status")
        if status is not None and "arming_state" in status.columns and (status["arming_state"] == 2).any():
            t_ref = status.index[(status["arming_state"] == 2).to_numpy()][0]

        def ref_of(alt):
            before = alt[(alt.index >= t_ref - 1.0) & (alt.index <= t_ref)].dropna()
            return before.median() if len(before) else alt.iloc[nearest_pos(alt.index.to_numpy(), t_ref)]

        out = pd.DataFrame({"baro_alt_m": main_alt.to_numpy()}, index=base)
        out["baro_height_m"] = out["baro_alt_m"] - ref_of(main_alt)
        t = base.to_numpy(dtype=float)
        if len(t) > 1:
            climb = pd.Series(np.gradient(out["baro_height_m"].to_numpy(), t), index=base)
            # Raw baro is noisy: average over ~1 s
            n = max(1, int(round(1.0 / max(np.median(np.diff(t)), 1e-3))))
            out["baro_climb_rate_m_s"] = climb.rolling(n, center=True, min_periods=1).mean()
        if has_air and "baro_pressure_pa" in air.columns:
            out["baro_pressure_hpa"] = air["baro_pressure_pa"].astype(float) / 100
        if has_air and "ambient_temperature" in air.columns:
            out["baro_temp_c"] = air["ambient_temperature"].astype(float)

        hd = dfs.get("derived_home_distance")
        if hd is not None and not hd.empty:
            out["ekf_height_m"] = nearest_align(hd["height_m"], base)
            out["baro_vs_ekf_err_m"] = out["baro_height_m"] - out["ekf_height_m"]  # + = baro reads higher

        heights = []
        for inst, df in sensors.items():
            h = nearest_align(df["_alt"] - ref_of(df["_alt"]), base)
            out[f"baro{inst}_alt_m"] = nearest_align(df["_alt"], base)
            out[f"baro{inst}_height_m"] = h
            if "temperature" in df.columns:
                out[f"baro{inst}_temp_c"] = nearest_align(df["temperature"].astype(float), base)
            heights.append(f"baro{inst}_height_m")
        if len(heights) > 1:
            out["baro_spread_m"] = out[heights].max(axis=1) - out[heights].min(axis=1)

        # The EKF's own check of the baro: innovation (observation - prediction) and test ratio (> 1 = rejected)
        aid = dfs.get("estimator_aid_src_baro_hgt")
        if aid is not None and not aid.empty:
            for src, dst in (("innovation", "ekf_baro_innov_m"), ("test_ratio", "ekf_baro_test_ratio")):
                if src in aid.columns:
                    out[dst] = nearest_align(aid[src].astype(float), base)
        return out

    def build_position_error(dfs):
        """Position and velocity tracking error: setpoint - actual, in local NED metres (north, east, down), with
        the actual position sampled at each setpoint time. Setpoint from vehicle_local_position_setpoint (what
        the position controller tracked), else trajectory_setpoint. PX4 leaves a position axis NaN while it's
        controlled by velocity only (stick moving in Position mode, Altitude mode, ...), so the error is NaN there."""
        if not _has(dfs, "vehicle_local_position", ["x", "y", "z"]):
            return None
        if _has(dfs, "vehicle_local_position_setpoint", ["x", "y", "z"]):
            sp = dfs["vehicle_local_position_setpoint"]
            pos, vel = ["x", "y", "z"], ["vx", "vy", "vz"]
        elif _has(dfs, "trajectory_setpoint", [f"position[{i}]" for i in range(3)]):
            sp = dfs["trajectory_setpoint"]
            pos, vel = [f"position[{i}]" for i in range(3)], [f"velocity[{i}]" for i in range(3)]
        else:
            return None
        if sp.empty:
            return None
        lpos = dfs["vehicle_local_position"]
        out = pd.DataFrame(index=sp.index)
        for axis, sp_col, act_col in zip(("north", "east", "down"), pos, ("x", "y", "z")):
            out[f"{axis}_sp_m"] = sp[sp_col].astype(float)
            out[f"{axis}_err_m"] = out[f"{axis}_sp_m"] - nearest_align(lpos[act_col], sp.index)
        out["horizontal_err_m"] = np.hypot(out["north_err_m"], out["east_err_m"])
        out["vertical_err_m"] = -out["down_err_m"]  # + = setpoint above the drone
        out["error_3d_m"] = np.hypot(out["horizontal_err_m"], out["down_err_m"])
        if set(vel).issubset(sp.columns) and _has(dfs, "vehicle_local_position", ["vx", "vy", "vz"]):
            ve = {axis: sp[s].astype(float) - nearest_align(lpos[a], sp.index)
                  for axis, s, a in zip(("north", "east", "down"), vel, ("vx", "vy", "vz"))}
            out["horizontal_vel_err_m_s"] = np.hypot(ve["north"], ve["east"])
            out["vertical_vel_err_m_s"] = -ve["down"]
        return out

    def build_altitude_setpoint(dfs):
        """Height and altitude setpoints next to the actual values, on the setpoint's timestamps.
        Height is above home, the same reference as derived_home_distance's height_m. Altitude is above mean sea
        level: the local position's ref_alt - z (else the home altitude + height). Setpoint from
        vehicle_local_position_setpoint, else trajectory_setpoint. PX4 leaves the height setpoint NaN while the
        height is flown on climb rate alone (throttle stick moving in Altitude / Position mode), and the climb
        rate setpoint is still there."""
        if not _has(dfs, "vehicle_local_position", ["z"]):
            return None
        if _has(dfs, "vehicle_local_position_setpoint", ["z"]):
            sp, z_col, vz_col = dfs["vehicle_local_position_setpoint"], "z", "vz"
        elif _has(dfs, "trajectory_setpoint", ["position[2]"]):
            sp, z_col, vz_col = dfs["trajectory_setpoint"], "position[2]", "velocity[2]"
        else:
            return None
        if sp.empty:
            return None
        lpos = dfs["vehicle_local_position"]
        hz = home_ned(dfs)[2]
        z_sp = sp[z_col].astype(float)
        z = nearest_align(lpos["z"].astype(float), sp.index)
        out = pd.DataFrame({"height_sp_m": -(z_sp - hz), "height_m": -(z - hz)}, index=sp.index)
        out["height_err_m"] = out["height_sp_m"] - out["height_m"]  # + = setpoint above the drone

        if "ref_alt" in lpos.columns and lpos["ref_alt"].notna().any():
            ref = nearest_align(lpos["ref_alt"].astype(float), sp.index)  # per sample: the EKF origin can reset
            out["altitude_sp_msl_m"] = ref - z_sp
            out["altitude_msl_m"] = ref - z
        else:
            home = dfs.get("home_position")
            if home is not None and "alt" in home.columns and home["alt"].notna().any():
                home_alt = float(home["alt"].dropna().iloc[-1])
                out["altitude_sp_msl_m"] = home_alt + out["height_sp_m"]
                out["altitude_msl_m"] = home_alt + out["height_m"]

        if vz_col in sp.columns:
            out["climb_rate_sp_m_s"] = -sp[vz_col].astype(float)
            if "vz" in lpos.columns:
                out["climb_rate_m_s"] = -nearest_align(lpos["vz"].astype(float), sp.index)
                out["climb_rate_err_m_s"] = out["climb_rate_sp_m_s"] - out["climb_rate_m_s"]
        # 1 = holding a height setpoint, 0 = flying on climb rate only (or no vertical setpoint)
        out["height_hold"] = z_sp.notna().astype(float)
        return out

    DERIVED_TOPICS = {
        "derived_position_error": build_position_error,
        "derived_altitude_setpoint": build_altitude_setpoint,
        "derived_home_distance": build_home_distance,
        "derived_home_yaw": build_home_yaw,
        "derived_speed": build_speed,
        "derived_attitude": build_attitude,
        "derived_attitude_setpoint": build_attitude_setpoint,
        "derived_battery": build_battery,
        "derived_gcs_heartbeat": build_gcs_heartbeat,
        "derived_imu_clipping": build_imu_clipping,
        "derived_compass_heading": build_compass_heading,
        "derived_thrust": build_thrust,
        "derived_yaw_estimator": build_yaw_estimator,
        "derived_baro_altitude": build_baro_altitude,
    }
    # Builders that also need the log's parameters (e.g. sensor calibration, motor count)
    _NEEDS_PARAMS = {"derived_compass_heading", "derived_thrust", "derived_baro_altitude"}

    def add_derived_topics(raw, params=None):
        """New topic dict with the built-in 'derived_' topics added (the input is not modified).
        params is the log's parameters ({name: value}, e.g. ulog.initial_parameters)."""
        out = dict(raw)
        for name, builder in DERIVED_TOPICS.items():
            df = builder(out, params or {}) if name in _NEEDS_PARAMS else builder(out)
            if df is not None and not df.empty:
                out[name] = df
        return out

    UPDATE_RATE_TOPIC = "update_rate"

    def build_update_rate(dfs, window=2.0, own_span=()):
        """Messages per second of every logged topic: one column per topic, on a shared time grid.

        Each point counts the messages within ±window/2 s. Topics in own_span (e.g. a radio CSV that
        only covers part of the log) are NaN outside their first..last row instead of 0.
        """
        topics = {name: df.index.to_numpy(dtype=float) for name, df in dfs.items()
                  if not name.startswith("derived_") and len(df)}
        if not topics:
            return None
        log_t = [t for name, t in topics.items() if name not in own_span] or list(topics.values())
        # Start no earlier than the log itself: a few topics carry one stale message from minutes before
        start, end = max(min(t[0] for t in log_t), 0.0), max(t[-1] for t in log_t)
        step = max(window / 4, 0.05)
        grid = np.arange(start, end + step / 2, step)
        # Clip the window at the ends of the log so the first/last points aren't under-counted
        lo, hi = np.maximum(grid - window / 2, start), np.minimum(grid + window / 2, end)
        span = np.maximum(hi - lo, 1e-9)
        out = {}
        for name, t in sorted(topics.items()):
            t = np.sort(t)
            rate = (np.searchsorted(t, hi, "right") - np.searchsorted(t, lo, "left")) / span
            if name in own_span:
                rate = np.where((grid >= t[0]) & (grid <= t[-1]), rate, np.nan)
            out[name] = rate
        return pd.DataFrame(out, index=pd.Index(grid, name="timestamp_seconds"))

    MESSAGE_AGE_TOPIC = "message_age"

    def build_message_age(dfs, own_span=(), max_points=20_000):
        """Seconds since each topic's latest message: a sawtooth that drops to 0 on every new message.

        Sampled every 0.05 s (coarser for long logs, to stay under max_points), so the peak just before a
        message can be missed by up to one step. NaN before a topic's first message, and after the last
        one for topics in own_span; otherwise it keeps climbing after a topic stops.
        """
        topics = {name: np.sort(df.index.to_numpy(dtype=float)) for name, df in dfs.items()
                  if not name.startswith("derived_") and len(df)}
        if not topics:
            return None
        log_t = [t for name, t in topics.items() if name not in own_span] or list(topics.values())
        start, end = max(min(t[0] for t in log_t), 0.0), max(t[-1] for t in log_t)
        step = max(0.05, (end - start) / max_points)
        grid = np.arange(start, end + step / 2, step)
        out = {}
        for name, t in sorted(topics.items()):
            last = np.searchsorted(t, grid, "right") - 1  # latest message at or before each grid point
            age = np.where(last >= 0, grid - t[np.maximum(last, 0)], np.nan)
            if name in own_span:
                age = np.where(grid <= t[-1], age, np.nan)
            out[name] = age
        return pd.DataFrame(out, index=pd.Index(grid, name="timestamp_seconds"))

    return (
        MESSAGE_AGE_TOPIC,
        UPDATE_RATE_TOPIC,
        add_derived_topics,
        build_message_age,
        build_update_rate,
        home_ned,
        nearest_align,
        nearest_pos,
        telemetry_links,
        wrap180,
    )


@app.cell
def _(nearest_align, np, pd, re, wrap180):
    def safe_name(column):
        """Column name as an expression variable: 'q[0]' -> 'q_0', 'voltage_cell_v[3]' -> 'voltage_cell_v_3'."""
        return re.sub(r"\W+", "_", column).strip("_")

    def eval_custom_field(dfs, topic, expr):
        """Evaluate a user expression on one topic, returning a Series on that topic's time index."""
        base = dfs[topic]
        t = pd.Series(base.index.to_numpy(dtype=float), index=base.index)

        def as_float(s):
            # PX4 stores many fields as small unsigned ints (e.g. uint8 rssi): in their own dtype, `rssi * -1`
            # raises and `a - b` wraps around, so expressions always see float64
            return s.astype("float64") if pd.api.types.is_numeric_dtype(s) else s

        def col(other_topic, column):
            """Any column of any topic, aligned onto the base topic's timestamps."""
            return as_float(nearest_align(dfs[other_topic][column], base.index))

        def diff(x):
            """Time derivative (per second)."""
            return pd.Series(np.gradient(np.asarray(x, dtype=float), t.to_numpy()), index=base.index)

        def integrate(x):
            """Cumulative time integral (trapezoidal), starting at 0."""
            v = np.nan_to_num(np.asarray(x, dtype=float))
            tt = t.to_numpy()
            return pd.Series(np.concatenate([[0], np.cumsum(np.diff(tt) * (v[1:] + v[:-1]) / 2)]), index=base.index)

        def smooth(x, seconds=1.0):
            """Centred rolling mean over roughly `seconds`."""
            dt = np.median(np.diff(t.to_numpy())) if len(t) > 1 else 1.0
            n = max(1, int(round(seconds / dt))) if dt > 0 else 1
            return pd.Series(np.asarray(x, dtype=float), index=base.index).rolling(n, center=True, min_periods=1).mean()

        namespace = {safe_name(c): as_float(base[c]) for c in base.columns}
        namespace.update(
            np=np, t=t, col=col, diff=diff, integrate=integrate, smooth=smooth,
            sqrt=np.sqrt, abs=np.abs, sin=np.sin, cos=np.cos, tan=np.tan, arctan2=np.arctan2,
            hypot=np.hypot, deg=np.degrees, rad=np.radians, wrap180=wrap180, clip=np.clip,
            where=np.where, log10=np.log10, exp=np.exp, minimum=np.minimum, maximum=np.maximum,
            pi=np.pi,
        )
        result = eval(expr, {"__builtins__": {}}, namespace)
        if np.isscalar(result):
            result = np.full(len(base), float(result))
        return pd.Series(np.asarray(result, dtype=float), index=base.index)

    def custom_topic_name(base_topic):
        return f"derived_custom_{base_topic.removeprefix('derived_')}"

    def apply_custom_fields(dfs, specs):
        """Add user-defined fields ({name, topic, expr}) as 'derived_custom_<topic>' topics.
        Returns (new topic dict, {field name: error message})."""
        out, errors = dict(dfs), {}
        for spec in specs:
            try:
                series = eval_custom_field(out, spec["topic"], spec["expr"])
            except KeyError as e:
                errors[spec["name"]] = f"not available in this log: {e}"
                continue
            except Exception as e:  # user-written expression; report rather than crash
                errors[spec["name"]] = f"{type(e).__name__}: {e}"
                continue
            key = custom_topic_name(spec["topic"])
            prev = out.get(key)
            out[key] = series.to_frame(spec["name"]) if prev is None else prev.assign(**{spec["name"]: series})
        return out, errors

    return apply_custom_fields, custom_topic_name, safe_name


@app.cell
def _(datetime, np, pd, re, telemetry_links, timezone):
    # PX4 vehicle_status.nav_state values
    NAV_STATES = {
        0: "Manual", 1: "Altitude", 2: "Position", 3: "Mission", 4: "Hold", 5: "RTL",
        6: "Position Slow", 10: "Acro", 12: "Descend", 13: "Termination", 14: "Offboard",
        15: "Stabilized", 17: "Takeoff", 18: "Land", 19: "Follow Target", 20: "Precision Land",
        21: "Orbit", 22: "VTOL Takeoff",
        **{23 + i: f"External {i + 1}" for i in range(8)},
    }

    def bool_regions(t, mask):
        """[(start, end)] for each run of True in mask; a run ends at the first False sample (or the end of the log)."""
        edges = np.diff(np.concatenate(([0], mask.astype(int), [0])))
        starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        return [(t[s], t[e] if e < len(t) else t[-1]) for s, e in zip(starts, ends)]

    # Readable names for the usual estimator reset counters; any other "*reset_count*" column is listed as topic.column
    _RESET_NAMES = {
        "quat_reset_counter": "attitude", "reset_count_quat": "attitude", "heading_reset_counter": "heading",
        "xy_reset_counter": "position NE", "reset_count_pos_ne": "position NE", "lat_lon_reset_counter": "lat/lon",
        "z_reset_counter": "position D", "reset_count_pod_d": "position D", "alt_reset_counter": "altitude",
        "vxy_reset_counter": "velocity NE", "reset_count_vel_ne": "velocity NE",
        "vz_reset_counter": "velocity D", "reset_count_vel_d": "velocity D",
        "terrain_reset_counter": "terrain", "dist_bottom_reset_counter": "distance to ground",
    }

    def estimator_resets_of(dfs, merge_s=0.25):
        """[(time, [what was reset])] for every step of an estimator reset counter (vehicle_attitude.quat_reset_counter,
        estimator_status.reset_count_*, vehicle_local/global_position.*_reset_counter, ...). The counters only ever
        step on a reset (uint8, so they can wrap), and the value at log start counts resets from before logging, so
        only changes are events. Steps within merge_s of each other are one event: a single EKF reset bumps
        several counters across topics."""
        steps = []
        for name, df in dfs.items():
            if name.startswith("derived_") or df.empty:
                continue
            for col in df.columns:
                if not re.search(r"reset_count", col):
                    continue
                v = pd.to_numeric(df[col], errors="coerce").to_numpy()
                changed = np.flatnonzero(np.diff(v) != 0) + 1
                changed = changed[np.isfinite(v[changed]) & np.isfinite(v[changed - 1])]
                what = _RESET_NAMES.get(col, f"{name}.{col}")
                if name.startswith("estimator_status["):  # a secondary EKF instance (multi-EKF)
                    what = f"EKF{name[len('estimator_status['):-1]} {what}"
                steps += [(float(df.index[i]), what) for i in changed]
        events = []
        for t, what in sorted(steps):
            if events and t - events[-1][0] <= merge_s:
                if what not in events[-1][1]:
                    events[-1][1].append(what)
            else:
                events.append((t, [what]))
        return events

    def failsafe_regions_of(dfs):
        """[(start, end, [active failsafe_flags])] from vehicle_status.failsafe."""
        status = dfs.get("vehicle_status")
        if status is None or "failsafe" not in status.columns:
            return []
        t = status.index.to_numpy()
        flags = dfs.get("failsafe_flags")
        regions = []
        for start, end in bool_regions(t, status["failsafe"].astype(bool).to_numpy()):
            reasons = []
            if flags is not None:
                row = flags.iloc[min(flags.index.searchsorted(start), len(flags) - 1)]
                # Flags are uint8; skip the timestamp and mode_req_* bitmasks
                reasons = [k for k, v in row.items() if k != "timestamp" and not k.startswith("mode_req") and v]
            regions.append((start, end, reasons))
        return regions

    def mode_regions_of(dfs):
        """[(start, end, mode name)] for each run of constant vehicle_status.nav_state."""
        status = dfs.get("vehicle_status")
        if status is None or "nav_state" not in status.columns or status.empty:
            return []
        t, nav = status.index.to_numpy(), status["nav_state"].to_numpy()
        change = np.flatnonzero(np.diff(nav) != 0) + 1
        starts = np.concatenate(([0], change))
        ends = np.concatenate((change, [len(t) - 1]))
        # ArduPilot logs carry their own mode names (the numbers depend on the vehicle type)
        names = status.attrs.get("nav_state_names", NAV_STATES)
        return [(t[s], t[e], names.get(int(nav[s]), f"mode {int(nav[s])}")) for s, e in zip(starts, ends)]

    def armed_regions_of(dfs):
        armed = dfs.get("actuator_armed")
        if armed is None or "armed" not in armed.columns:
            return []
        return bool_regions(armed.index.to_numpy(), armed["armed"].astype(bool).to_numpy())

    def first_arm_time(dfs):
        regions = armed_regions_of(dfs)
        return regions[0][0] if regions else 0.0

    # telemetry_status.mode (PX4 MAV_x_MODE)
    MAVLINK_MODES = {
        0: "Normal", 1: "Custom", 2: "Onboard", 3: "OSD", 4: "Magic", 5: "Config", 6: "Iridium", 7: "Minimal",
        8: "External Vision", 9: "External Vision Minimal", 10: "Gimbal", 11: "Onboard Low Bandwidth",
        12: "uAvionix", 13: "Low Bandwidth",
    }

    def gcs_heartbeat_losses(dfs):
        """[(source, start, end)] for every stretch without a GCS heartbeat after one was first seen on a link,
        plus PX4's own vehicle_status.gcs_connection_lost periods."""
        losses = []
        for i, link in telemetry_links(dfs).items():
            if "heartbeat_type_gcs" not in link.columns or not link["heartbeat_type_gcs"].any():
                continue
            hb = link["heartbeat_type_gcs"].astype(bool).to_numpy()
            t = link.index.to_numpy()
            first = t[np.argmax(hb)]
            losses += [(f"Link {i}", b, e) for b, e in bool_regions(t, ~hb) if b > first]
        status = dfs.get("vehicle_status")
        if status is not None and "gcs_connection_lost" in status.columns:
            losses += [("PX4 GCS connection lost", b, e)
                       for b, e in bool_regions(status.index.to_numpy(), status["gcs_connection_lost"].astype(bool).to_numpy())]
        return sorted(losses, key=lambda r: r[1])

    def gcs_gap_regions_of(dfs):
        """[(start, end)] where no link had a GCS heartbeat, after the first one was received."""
        hb = dfs.get("derived_gcs_heartbeat")
        if hb is None or not hb["gcs_heartbeat_any"].any():
            return []
        seen = hb["gcs_heartbeat_any"].astype(bool).to_numpy()
        t = hb.index.to_numpy()
        first = t[np.argmax(seen)]
        return [(b, e) for b, e in bool_regions(t, ~seen) if b > first]

    def gcs_link_table(dfs):
        """One row per MAVLink link: its mode, GCS heartbeat coverage and message loss."""
        rows, losses = [], [src for src, _, _ in gcs_heartbeat_losses(dfs)]
        for i, link in telemetry_links(dfs).items():
            hb = link["heartbeat_type_gcs"].astype(bool) if "heartbeat_type_gcs" in link.columns else pd.Series(dtype=bool)
            seen = link.index[hb.to_numpy()] if len(hb) else []
            mode = int(link["mode"].iloc[-1]) if "mode" in link.columns and len(link) else None
            rows.append({
                "Link": f"Link {i}",
                "Mode": MAVLINK_MODES.get(mode, f"mode {mode}") if mode is not None else "",
                # The link's configured max data rate (MAV_x_RATE, or the auto value PX4 chose for 0)
                "Rate cap (B/s)": link["data_rate"].iloc[-1] if "data_rate" in link.columns and len(link) else np.nan,
                "GCS heartbeat (% of log)": 100 * hb.mean() if len(hb) else np.nan,
                "First heartbeat (s)": seen[0] if len(seen) else np.nan,
                "Last heartbeat (s)": seen[-1] if len(seen) else np.nan,
                "Heartbeat losses": losses.count(f"Link {i}"),
                "RX rate (B/s)": link["rx_rate_avg"].mean() if "rx_rate_avg" in link.columns else np.nan,
                "TX rate (B/s)": link["tx_rate_avg"].mean() if "tx_rate_avg" in link.columns else np.nan,
                "RX + TX rate (B/s)": (link["rx_rate_avg"] + link["tx_rate_avg"]).mean()
                if {"rx_rate_avg", "tx_rate_avg"}.issubset(link.columns) else np.nan,
                "RX messages lost (%)": 100 * link["rx_message_lost_rate"].iloc[-1] if "rx_message_lost_rate" in link.columns else np.nan,
            })
        table = pd.DataFrame(rows)
        # telemetry_status rates are float32, which would display as e.g. 3484.100098 even after rounding
        return table.astype({c: "float64" for c in table.select_dtypes("float32").columns})

    def summarize(dfs, ulog=None):
        """Headline numbers for one log: {label: value} (missing topics are skipped)."""
        s = {}
        if ulog is not None:
            s["Log duration (s)"] = (ulog.last_timestamp - ulog.start_timestamp) / 1e6
        armed = armed_regions_of(dfs)
        if armed:
            s["Armed time (s)"] = sum(e - b for b, e in armed)
        if "derived_home_distance" in dfs:
            d = dfs["derived_home_distance"]
            s["Max horizontal distance (m)"] = d["horizontal_m"].max()
            s["Max 3D distance (m)"] = d["distance_3d_m"].max()
            s["Max height (m)"] = d["height_m"].max()
        if "derived_speed" in dfs:
            s["Max ground speed (km/h)"] = dfs["derived_speed"]["ground_speed_kmh"].max()
            s["Max climb rate (m/s)"] = dfs["derived_speed"]["climb_rate_m_s"].max()
        if "derived_attitude" in dfs:
            s["Max tilt (deg)"] = dfs["derived_attitude"]["tilt_deg"].max()
        bat = dfs.get("battery_status")
        if bat is not None and "voltage_v" in bat.columns:
            v = bat["voltage_v"][bat["voltage_v"] > 0]
            if not v.empty:
                s["Min battery voltage (V)"] = v.min()
            if "discharged_mah" in bat.columns:
                s["Discharged (mAh)"] = bat["discharged_mah"].max()
        if "derived_battery" in dfs:
            s["Energy used (Wh)"] = dfs["derived_battery"]["energy_used_wh"].iloc[-1]
            s["Peak power (W)"] = dfs["derived_battery"]["power_w"].max()
        s["Failsafes"] = len(failsafe_regions_of(dfs))
        s["Estimator resets"] = len(estimator_resets_of(dfs))
        if "derived_gcs_heartbeat" in dfs:
            hb = dfs["derived_gcs_heartbeat"]
            s["GCS heartbeat (% of log)"] = 100 * hb["gcs_heartbeat_any"].mean()
            if "gcs_connection_lost" in hb.columns:
                s["GCS connection losses"] = sum(1 for src, _, _ in gcs_heartbeat_losses(dfs) if src.startswith("PX4"))
        return {k: (float(v) if pd.notna(v) else np.nan) for k, v in s.items()}

    def log_start_utc(dfs):
        """UTC datetime of the log start from GPS time, or None if the log never had a GPS time fix."""
        gps = dfs.get("vehicle_gps_position")
        if gps is None or "time_utc_usec" not in gps.columns or not (gps["time_utc_usec"] > 0).any():
            return None
        first = gps[gps["time_utc_usec"] > 0].iloc[0]
        return datetime.fromtimestamp((first["time_utc_usec"] / 1e6) - first.name, tz=timezone.utc)

    def validity_options(dfs):
        """"topic -> column" for every 0/1 validity flag, e.g. manual_control_setpoint -> valid.

        Bitmasks such as valid_nav_states_mask aren't 0/1 so they're left out, as are the estimator's
        cs_* status flags (cs_valid_fake_pos says fake-position mode is on, not that something is valid).
        """
        out = []
        for name, df in sorted(dfs.items()):
            for c in df.columns:
                if "valid" in c.lower() and not c.startswith("cs_") and len(df[c]) and df[c].isin([0, 1]).all():
                    out.append(f"{name} -> {c}")
        return out

    def invalid_regions_of(dfs, selections):
        """[(start, end, selection)] while each flag says invalid: 0 for '..._valid', 1 for '..._invalid'."""
        regions = []
        for sel in selections:
            topic, col = sel.split(" -> ", 1)
            flag = dfs[topic][col].to_numpy()
            bad = flag == 1 if "invalid" in col.lower() else flag == 0
            regions += [(b, e, sel) for b, e in bool_regions(dfs[topic].index.to_numpy(), bad)]
        return regions

    return (
        estimator_resets_of,
        failsafe_regions_of,
        gcs_gap_regions_of,
        gcs_heartbeat_losses,
        gcs_link_table,
        invalid_regions_of,
        log_start_utc,
        mode_regions_of,
        summarize,
        validity_options,
    )


@app.cell
def _(THEME, go, home_ned, make_subplots, nearest_align, nearest_pos, np, pd):
    # Matplotlib's tab10 cycle, minus red (reserved for failsafes and home)
    PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b", "#e377c2"]
    # Points sent to the browser per plot. A plot is ~1500 px wide, so more than a few thousand points per
    # line add nothing visible but make every redraw (each click, each slider move) slower.
    POINT_BUDGET = 60_000
    MIN_POINTS_PER_TRACE = 5_000

    def decimate(series, max_points):
        """At most ~max_points samples of a time-indexed series. Keeps the min and max of each slice of time,
        so spikes and dropouts survive (plain every-nth-sample thinning can skip them)."""
        n = len(series)
        if n <= max_points:
            return series
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        k = -(-n // (max_points // 2))  # samples per slice, rounded up
        padded = np.full(-(-n // k) * k, np.nan)
        padded[:n] = values
        rows = padded.reshape(-1, k)
        nan = np.isnan(rows)
        lo = np.where(nan, np.inf, rows).argmin(axis=1)
        hi = np.where(nan, -np.inf, rows).argmax(axis=1)
        start = np.arange(len(rows)) * k
        keep = np.unique(np.concatenate([start + lo, start + hi]))
        return series.iloc[keep[keep < n]]

    def compact(values):
        """float32 copy for the browser: half the size of float64, still ~7 significant digits."""
        try:
            return np.asarray(values, dtype=np.float32)
        except (TypeError, ValueError):  # non-numeric, e.g. text
            return np.asarray(values)

    INVALID_COLORS = ["#b07cff", "#4dd0e1", "#ff8a65", "#aed581", "#f06292", "#90a4ae"]
    RESET_COLOR = "#17becf"  # tab10 cyan: not used by PALETTE, failsafes (red) or GCS gaps (amber)

    def make_telemetry_figure(dfs, selections, sel_t=None, failsafes=(), modes=(), stacked=False, x_sel=None, gcs_gaps=(),
                              log_vars=(), x_log=False, style="lines", invalids=(), title=None, multi_y=False, resets=()):
        """Selected variables against time, or against another variable when x_sel ("topic -> column") is given.
        Variables in log_vars get a log y axis: their own panel's when stacked, else the shared one (only if all are log).
        multi_y (ignored when stacked) overlays every variable on one plot, each with its own Y axis and scale,
        alternating left and right; the axis is coloured like its line. log_vars then apply per axis.
        x_log puts the (shared) X axis on a log scale. style is a Plotly scatter mode: "lines", "markers" or "lines+markers".
        invalids is [(start, end, "topic -> flag")]: shaded per flag, one colour each, with a legend entry.
        resets is [(time, [what was reset])] (estimator_resets_of): a dotted vertical line each, labelled.
        Every trace carries its sample times as customdata, so a clicked point can always be mapped back to a time.
        title (e.g. the log's file name) is shown above the plot."""
        n = len(selections)
        # Stacked panels each show their own X tick labels, so leave a gap between panels for them
        gap_px = 28 * THEME["height"]
        fig_height = round((max(450, 180 * n) + 28 * max(n - 1, 0) if stacked else 480) * THEME["height"])
        plot_px = max(fig_height - (80 if title else 40) - 40, 1)
        fig = (make_subplots(rows=n, cols=1, shared_xaxes=True,
                             vertical_spacing=min(gap_px / plot_px, 0.9 / max(n - 1, 1)))
               if stacked else go.Figure())
        x_series = dfs[x_sel.split(" -> ")[0]][x_sel.split(" -> ")[1]] if x_sel else None
        multi_y = multi_y and not stacked and n > 1

        def yref(i):
            """Name of variable i's Y axis on a trace ("y", "y2", ...) when each variable has its own."""
            return "y" if i == 0 else f"y{i + 1}"

        per_trace = max(MIN_POINTS_PER_TRACE, POINT_BUDGET // max(n, 1))
        for i, sel in enumerate(selections):
            topic, col = sel.split(" -> ", 1)
            series = decimate(dfs[topic][col], per_trace)
            trace_type = go.Scattergl if len(series) > 5_000 else go.Scatter
            if x_series is None:
                xs = compact(series.index)
                hover = None
            else:
                # Sample the X variable at each Y sample's time
                xs = compact(nearest_align(x_series, series.index).to_numpy())
                hover = f"{x_sel}: %{{x:.4g}}<br>{sel}: %{{y:.4g}}<br>t = %{{customdata:.2f}} s<extra></extra>"
            # Smaller points for dense series so a scatter doesn't turn into a solid band
            marker = dict(size=3 if len(series) > 5000 else 6) if "markers" in style else None
            trace = trace_type(x=xs, y=compact(series.to_numpy()), mode=style, name=sel, marker=marker,
                               customdata=compact(series.index), hovertemplate=hover)
            if stacked:
                fig.add_trace(trace, row=i + 1, col=1)
                fig.update_yaxes(title_text=col, row=i + 1, col=1, type="log" if sel in log_vars else "linear")
            elif multi_y:
                color = PALETTE[i % len(PALETTE)]
                trace.update(yaxis=yref(i), line=dict(color=color), marker=dict(marker or {}, color=color))
                fig.add_trace(trace)
                # First axis on the left, second on the right, then further ones pushed outwards on alternating sides
                axis = dict(
                    title=dict(text=col, font=dict(color=color)), tickfont=dict(color=color),
                    type="log" if sel in log_vars else "linear", showgrid=i == 0, zeroline=False,
                    side="left" if i % 2 == 0 else "right", automargin=True,  # margins grow to fit the extra axes
                )
                if i > 0:
                    axis["overlaying"] = "y"
                if i >= 2:
                    axis.update(anchor="free", autoshift=True, position=0 if i % 2 == 0 else 1)
                fig.update_layout({"yaxis" if i == 0 else f"yaxis{i + 1}": axis})
            else:
                fig.add_trace(trace)
        if not stacked and not multi_y and selections:
            # One shared Y axis: name it after the first plotted column
            fig.update_yaxes(title_text=selections[0].split(" -> ", 1)[1])
            if set(selections) <= set(log_vars):
                fig.update_yaxes(type="log")
        layout_title = dict(text=title, x=0.5, xanchor="center", y=0.99, yanchor="top", font=dict(size=15)) if title else None
        top_margin = 80 if title else 40

        if x_series is not None:
            # Time regions don't map onto a non-time axis: mark the selected moment on each trace instead
            if sel_t is not None:
                for i, sel in enumerate(selections):
                    topic, col = sel.split(" -> ", 1)
                    y = dfs[topic][col]
                    if y.empty:
                        continue
                    p = nearest_pos(y.index.to_numpy(), sel_t)
                    marker = go.Scatter(
                        x=[nearest_align(x_series, y.index[[p]]).iloc[0]], y=[y.iloc[p]], mode="markers",
                        marker=dict(size=12, color="magenta", symbol="diamond", line=dict(color="white", width=2)),
                        customdata=[y.index[p]], name=f"Selected ({sel_t:.2f} s)", showlegend=i == 0,
                        hovertemplate="t = %{customdata:.2f} s<extra></extra>",
                    )
                    if multi_y:
                        marker.update(yaxis=yref(i))
                    fig.add_trace(marker, row=i + 1, col=1) if stacked else fig.add_trace(marker)
            fig.update_layout(
                template=THEME["template"], hovermode="closest", clickmode="event+select",
                height=fig_height,
                margin=dict(l=60, r=20, t=top_margin, b=40),
                legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
                title=layout_title,
                uirevision=f"telemetry-{x_sel}",
            )
            fig.update_xaxes(title_text=x_sel, row=n, col=1) if stacked else fig.update_xaxes(title_text=x_sel)
            fig.update_xaxes(showticklabels=True)  # tick labels on every stacked panel, not just the bottom one
            if x_log:
                fig.update_xaxes(type="log")
            return fig

        span = dict(row="all", col=1) if stacked else {}
        # Time range of the plotted data. Plotly widens the axis to fit any text placed in data coordinates,
        # so a label starting near the end of the log is right-aligned to its region's end (clipped to the data)
        # and runs back over the plot instead of past it.
        _idx = [dfs[sel.split(" -> ")[0]].index for sel in selections if len(dfs[sel.split(" -> ")[0]])]
        t_lo = min((i.min() for i in _idx), default=0.0)
        t_hi = max((i.max() for i in _idx), default=1.0)

        def clip(start, end):
            """The region start..end limited to the data's time range (shapes also widen the axis)."""
            return (max(start, t_lo), min(end, t_hi)) if _idx else (start, end)

        def label_pos(start, end):
            """x, xanchor and align for a label on the region start..end."""
            if t_hi > t_lo and (start - t_lo) / (t_hi - t_lo) > 0.7:
                return dict(x=min(max(end, start), t_hi), xanchor="right", align="right")
            return dict(x=max(start, t_lo), xanchor="left", align="left")

        if modes:
            total = max(e for _, e, _ in modes) - min(b for b, _, _ in modes) or 1
            colors = {}
            for start, end, name in modes:
                color = colors.setdefault(name, PALETTE[len(colors) % len(PALETTE)])
                fig.add_vrect(x0=clip(start, end)[0], x1=clip(start, end)[1], fillcolor=color, opacity=0.13, line_width=0, layer="below", **span)
                if (end - start) / total > 0.03:  # only label segments wide enough to read
                    fig.add_annotation(**label_pos(start, end), y=0, xref="x", yref="paper", text=name, showarrow=False,
                                       yanchor="bottom", font=dict(size=10, color=color))
        for start, end, reasons in failsafes:
            fig.add_vrect(x0=clip(start, end)[0], x1=clip(start, end)[1], fillcolor="red", opacity=0.2, line_width=0, layer="below", **span)
            fig.add_annotation(
                **label_pos(start, end), y=1, xref="x", yref="paper", showarrow=False, yanchor="top",
                font=dict(size=10, color="#d62728"),
                text="Failsafe:<br>" + ("<br>".join(r.replace("_", " ") for r in reasons) or "no flags recorded"),
            )
        t_span = max((s.index.max() for s in (dfs[sel.split(" -> ")[0]] for sel in selections) if len(s)), default=1) or 1
        for start, end in gcs_gaps:
            # Outlined so sub-second dropouts still show; long ones labelled one row above the flight-mode labels
            fig.add_vrect(x0=clip(start, end)[0], x1=clip(start, end)[1], fillcolor="#f0b429", opacity=0.22, layer="below",
                          line=dict(color="#f0b429", width=1), **span)
            if (end - start) / t_span < 0.02:
                continue
            fig.add_annotation(**label_pos(start, end), y=0, xref="x", yref="paper", yshift=16, showarrow=False,
                               yanchor="bottom", font=dict(size=10, color=THEME["gap_text"]),
                               text=f"GCS lost {end - start:.1f} s")
        flag_colors = {}
        for start, end, flag in invalids:
            color = flag_colors.setdefault(flag, INVALID_COLORS[len(flag_colors) % len(INVALID_COLORS)])
            fig.add_vrect(x0=clip(start, end)[0], x1=clip(start, end)[1], fillcolor=color, opacity=0.2, layer="below",
                          line=dict(color=color, width=1), **span)
        for flag, color in flag_colors.items():
            # Legend-only entry naming what each shade means (vrects don't appear in the legend)
            key = go.Scatter(x=[None], y=[None], mode="markers", name=f"Invalid: {flag}",
                             marker=dict(symbol="square", size=12, color=color, opacity=0.6))
            fig.add_trace(key, row=1, col=1) if stacked else fig.add_trace(key)
        for t, what in resets:
            if not t_lo <= t <= t_hi:
                continue  # outside the plotted data: would only widen the axis
            fig.add_vline(x=t, line_width=1.5, line_dash="dot", line_color=RESET_COLOR, **span)
            # Vertical text beside the line, so resets close together don't overlap; hover shows it in full
            fig.add_annotation(x=t, y=0.5, xref="x", yref="paper", showarrow=False, textangle=-90, xanchor="left",
                               font=dict(size=10, color=RESET_COLOR), text="Reset: " + ", ".join(what),
                               hovertext=f"Estimator reset at {t:.2f} s:<br>" + "<br>".join(what))
        if resets:
            key = go.Scatter(x=[None], y=[None], mode="lines", name="Estimator reset",
                             line=dict(color=RESET_COLOR, width=1.5, dash="dot"))
            fig.add_trace(key, row=1, col=1) if stacked else fig.add_trace(key)
        if sel_t is not None:
            fig.add_vline(x=sel_t, line_width=2, line_dash="dash", line_color="magenta", **span)

        fig.update_layout(
            template=THEME["template"],
            hovermode="x unified",
            clickmode="event+select",
            height=fig_height,
            margin=dict(l=60, r=20, t=top_margin, b=40),
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
            title=layout_title,
            uirevision="telemetry",
        )
        fig.update_xaxes(title_text="Time (s)", row=n, col=1) if stacked else fig.update_xaxes(title_text="Time (s)")
        fig.update_xaxes(showticklabels=True)  # tick labels on every stacked panel, not just the bottom one
        if x_log:
            fig.update_xaxes(type="log")
        return fig

    def make_path_figure(dfs, sel_t=None, color_by="Solid", n_cones=60, color_series=None):
        """3D path in ENU (x=east, y=north, z=up) with nose-direction cones and the selected-time marker."""
        pos = dfs["vehicle_local_position"][["x", "y", "z"]].dropna()
        path = pos.iloc[:: max(1, len(pos) // 6000)]
        east, north, up = path["y"], path["x"], -path["z"]

        color_sources = {
            "Time": lambda: pd.Series(path.index.to_numpy(), index=path.index),
            "Height": lambda: dfs["derived_home_distance"]["height_m"],
            "Ground speed (km/h)": lambda: dfs["derived_speed"]["ground_speed_kmh"],
            "Horizontal distance (m)": lambda: dfs["derived_home_distance"]["horizontal_m"],
            "Tilt (deg)": lambda: dfs["derived_attitude"]["tilt_deg"],
        }
        if color_by == "First plotted variable" and color_series is not None:
            label, raw_color = color_series
        elif color_by in color_sources:
            label, raw_color = color_by, color_sources[color_by]()
        else:
            label, raw_color = None, None

        fig = go.Figure()
        hover = "East: %{x:.1f} m<br>North: %{y:.1f} m<br>Up: %{z:.1f} m<br><b>t = %{customdata:.2f} s</b><extra></extra>"
        if raw_color is None:
            line = dict(color=PALETTE[0], width=3)
        else:
            line = dict(color=nearest_align(raw_color, path.index).to_numpy(), colorscale="Viridis", width=5,
                        colorbar=dict(title=dict(text=label, side="right"), thickness=12, x=1.0,
                                      outlinecolor=THEME["fg"], outlinewidth=1, ticks="outside"))
        fig.add_trace(go.Scatter3d(x=east, y=north, z=up, mode="lines", line=line, name="Flight path",
                                   customdata=path.index, hovertemplate=hover))

        att = dfs.get("vehicle_attitude")
        if n_cones > 0 and att is not None and "q[0]" in att.columns:
            times = np.linspace(pos.index[0], pos.index[-1], n_cones)
            at = pos.iloc[[nearest_pos(pos.index.to_numpy(), t) for t in times]]
            q = att[["q[0]", "q[1]", "q[2]", "q[3]"]].dropna()
            qs = q.iloc[[nearest_pos(q.index.to_numpy(), t) for t in at.index]].to_numpy()
            q0, q1, q2, q3 = qs.T
            # Body x axis (nose) in NED
            v_n = q0**2 + q1**2 - q2**2 - q3**2
            v_e = 2 * (q1 * q2 + q0 * q3)
            v_d = 2 * (q1 * q3 - q0 * q2)
            extent = float(np.ptp(pos.to_numpy(), axis=0).max())
            fig.add_trace(go.Cone(
                x=at["y"], y=at["x"], z=-at["z"], u=v_e, v=v_n, w=-v_d,
                sizemode="raw", sizeref=max(0.5, extent * 0.03), anchor="tail",
                showscale=False, colorscale=[[0, "#ff7f0e"], [1, "#ff7f0e"]],
                name="Nose direction", showlegend=True, hoverinfo="skip",
            ))

        hx, hy, hz = home_ned(dfs)
        fig.add_trace(go.Scatter3d(x=[hy], y=[hx], z=[-hz], mode="markers", name="Home",
                                   marker=dict(size=7, color="#d62728", line=dict(color=THEME["fg"], width=1))))
        if sel_t is not None:
            p = pos.iloc[nearest_pos(pos.index.to_numpy(), sel_t)]
            fig.add_trace(go.Scatter3d(
                x=[p["y"]], y=[p["x"]], z=[-p["z"]], mode="markers", name=f"Selected ({sel_t:.2f} s)",
                marker=dict(size=10, color="magenta", symbol="diamond", line=dict(color="white", width=2)),
            ))
        fig.update_layout(
            template=THEME["template"],
            height=round(650 * THEME["height"]),
            margin=dict(l=0, r=0, t=30, b=0),
            scene=dict(xaxis_title="East (m)", yaxis_title="North (m)", zaxis_title="Up (m)", aspectmode="data"),
            legend=dict(orientation="h", y=1.0, x=0),
            uirevision="path",
        )
        return fig

    def make_map_figure(dfs, sel_t=None):
        """GPS ground track on an OpenStreetMap basemap (needs internet for tiles)."""
        if "vehicle_global_position" in dfs:
            gp = dfs["vehicle_global_position"][["lat", "lon"]]
        else:
            gp = dfs["vehicle_gps_position"][["latitude_deg", "longitude_deg"]].set_axis(["lat", "lon"], axis=1)
        gp = gp.dropna()
        gp = gp[(gp["lat"] != 0) | (gp["lon"] != 0)]
        track = gp.iloc[:: max(1, len(gp) // 5000)]
        fig = go.Figure(go.Scattermap(
            lat=track["lat"], lon=track["lon"], mode="lines", line=dict(width=3, color="#1f77b4"),
            name="Track", customdata=track.index, hovertemplate="t = %{customdata:.2f} s<extra></extra>",
        ))
        home = dfs.get("home_position")
        if home is not None and {"lat", "lon"}.issubset(home.columns) and home[["lat", "lon"]].dropna().size:
            h = home[["lat", "lon"]].dropna().iloc[-1]
            fig.add_trace(go.Scattermap(lat=[h["lat"]], lon=[h["lon"]], mode="markers", name="Home",
                                        marker=dict(size=14, color="red")))
        if sel_t is not None:
            p = gp.iloc[nearest_pos(gp.index.to_numpy(), sel_t)]
            fig.add_trace(go.Scattermap(lat=[p["lat"]], lon=[p["lon"]], mode="markers",
                                        name=f"Selected ({sel_t:.2f} s)", marker=dict(size=16, color="magenta")))
        span = max(gp["lat"].max() - gp["lat"].min(), (gp["lon"].max() - gp["lon"].min()) * 0.7, 1e-4)
        fig.update_layout(
            map=dict(style="open-street-map", zoom=float(np.clip(np.log2(360 / span) - 1.2, 1, 19)),
                     center=dict(lat=gp["lat"].mean(), lon=gp["lon"].mean())),
            template=THEME["template"], height=round(650 * THEME["height"]), margin=dict(l=0, r=0, t=0, b=0),
            legend=dict(orientation="h", y=1.0, x=0), uirevision="map",
        )
        return fig

    def readout_frame(dfs, sel_t, selections, modes=()):
        """Value of key quantities and every plotted variable at time sel_t."""
        def at(topic, col):
            df = dfs.get(topic)
            if df is None or col not in df.columns or df.empty:
                return None
            return df[col].iloc[nearest_pos(df.index.to_numpy(), sel_t)]

        rows = [("Time (s)", f"{sel_t:.2f}")]
        mode = next((name for b, e, name in modes if b <= sel_t <= e), None)
        if mode:
            rows.append(("Flight mode", mode))
        for label, topic, col, fmt in [
            ("Horizontal dist (m)", "derived_home_distance", "horizontal_m", "{:.1f}"),
            ("Height (m)", "derived_home_distance", "height_m", "{:.1f}"),
            ("Ground speed (km/h)", "derived_speed", "ground_speed_kmh", "{:.1f}"),
            ("Tilt (deg)", "derived_attitude", "tilt_deg", "{:.0f}"),
            ("Battery (V)", "battery_status", "voltage_v", "{:.2f}"),
            ("Yaw to home (deg)", "derived_home_yaw", "yaw_to_home_deg", "{:.0f}"),
        ]:
            v = at(topic, col)
            if v is not None and pd.notna(v):
                rows.append((label, fmt.format(v)))
        for sel in selections:
            v = at(*sel.split(" -> ", 1))
            rows.append((sel, f"{v:.4g}" if isinstance(v, (int, float, np.number)) and pd.notna(v) else str(v)))
        return pd.DataFrame(rows, columns=["Quantity", "Value"])

    # Past this many logs, per-log lines get unreadable (and would reuse colours): compare views aggregate instead
    MAX_LINE_LOGS = len(PALETTE)

    def plot_distance_vs_rssi(logs, rssi_topic="radio_status", rssi_col="rssi", bin_m=25.0, tolerance=0.5, show_raw=None):
        """Median RSSI per distance-from-home bin (with the 25-75% band) for {label: topic dict}.
        More than MAX_LINE_LOGS logs are pooled into a single series."""
        if show_raw is None:
            show_raw = len(logs) == 1
        samples = {}
        for label, log in logs.items():
            if "derived_home_distance" not in log or rssi_col not in log.get(rssi_topic, pd.DataFrame()).columns:
                continue
            samples[label] = pd.merge_asof(
                log[rssi_topic][[rssi_col]].sort_index(),
                log["derived_home_distance"][["distance_3d_m"]].sort_index(),
                left_index=True, right_index=True, direction="nearest", tolerance=tolerance,
            ).dropna()
        if len(samples) > MAX_LINE_LOGS:
            samples = {f"All {len(samples)} logs": pd.concat(samples.values(), ignore_index=True)}
        fig = go.Figure()
        for i, (label, merged) in enumerate(samples.items()):
            color = PALETTE[i % len(PALETTE)]
            rgb = tuple(int(color[k:k + 2], 16) for k in (1, 3, 5))
            merged["bin_m"] = (merged["distance_3d_m"] // bin_m) * bin_m + bin_m / 2
            stats = merged.groupby("bin_m")[rssi_col].agg(
                median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), n="count",
            ).reset_index()
            group = dict(legendgroup=label)
            if show_raw:
                # A faint background cloud: every nth sample looks the same and keeps redraws quick
                raw = merged.iloc[:: max(1, len(merged) // POINT_BUDGET)]
                fig.add_trace(go.Scattergl(x=compact(raw["distance_3d_m"]), y=compact(raw[rssi_col]), mode="markers",
                                           marker=dict(size=3, color=color, opacity=0.1),
                                           name=f"{label}: raw", hoverinfo="skip", **group))
            fig.add_trace(go.Scatter(x=stats["bin_m"], y=stats["q75"], mode="lines", line=dict(width=0),
                                     showlegend=False, hoverinfo="skip", **group))
            fig.add_trace(go.Scatter(x=stats["bin_m"], y=stats["q25"], mode="lines", line=dict(width=0),
                                     fill="tonexty", fillcolor=f"rgba({rgb[0]}, {rgb[1]}, {rgb[2]}, 0.2)",
                                     name=f"{label}: middle 50%", hoverinfo="skip", **group))
            fig.add_trace(go.Scatter(
                x=stats["bin_m"], y=stats["median"], mode="lines+markers",
                line=dict(color=color, width=2), marker=dict(size=8, color=color, line=dict(color=THEME["outline"], width=2)),
                name=f"{label}: median", customdata=stats[["q25", "q75", "n"]],
                hovertemplate=(f"<b>{label}</b><br>%{{x:.0f}} m (±{bin_m / 2:g} m)<br>Median: %{{y:.0f}}"
                               "<br>Middle 50%: %{customdata[0]:.0f} – %{customdata[1]:.0f}"
                               "<br>Samples: %{customdata[2]}<extra></extra>"),
                **group,
            ))
        fig.update_layout(
            title=f"{rssi_topic} → {rssi_col} vs distance from home",
            xaxis_title="3D distance from home (m)", yaxis_title=rssi_col,
            template=THEME["template"], hovermode="closest", height=round(480 * THEME["height"]),
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
        )
        return fig

    def make_fleet_trend_figure(fleet, metric, x_col):
        """One dot per log: `metric` against flight order, date or another metric.
        Ordered x axes also get a rolling median so the trend reads through the scatter."""
        d = fleet.dropna(subset=[metric, x_col]).sort_values(x_col).reset_index(drop=True)
        fig = go.Figure()
        if d.empty:
            return fig
        x_hover = "%{x|%Y-%m-%d %H:%M}" if x_col == "Date" else "%{x:,.4g}"
        fig.add_trace(go.Scatter(
            x=d[x_col], y=d[metric], mode="markers", name="Log",
            marker=dict(size=8, color=PALETTE[0], opacity=0.85, line=dict(color=THEME["outline"], width=1)),
            customdata=d[["Log"]],
            hovertemplate=f"<b>%{{customdata[0]}}</b><br>{x_col}: {x_hover}<br>{metric}: %{{y:,.1f}}<extra></extra>",
        ))
        if x_col in ("Flight #", "Date") and len(d) >= 5:
            window = max(5, len(d) // 10)
            fig.add_trace(go.Scatter(
                x=d[x_col], y=d[metric].rolling(window, center=True, min_periods=max(1, window // 2)).median(),
                mode="lines", line=dict(color=PALETTE[1], width=2), name=f"Rolling median ({window} logs)",
                hoverinfo="skip",
            ))
        best = d.loc[d[metric].idxmax()]
        fig.add_annotation(x=best[x_col], y=best[metric], text=f"Max: {best[metric]:,.1f}<br>{best['Log']}",
                           showarrow=True, arrowhead=0, ax=0, ay=-36, font=dict(size=11, color=THEME["muted"]))
        fig.update_layout(
            template=THEME["template"], hovermode="closest", height=round(450 * THEME["height"]),
            margin=dict(l=60, r=20, t=50, b=40), xaxis_title=x_col, yaxis_title=metric,
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0),
            showlegend=len(fig.data) > 1,
        )
        return fig

    def make_fleet_histogram(fleet, metric):
        """Distribution of `metric` across logs, with the median and 90th percentile marked."""
        v = fleet[metric].dropna()
        fig = go.Figure(go.Histogram(
            x=v, nbinsx=int(np.clip(2 * np.sqrt(len(v)), 10, 40)),
            marker=dict(color=PALETTE[0], line=dict(color=THEME["outline"], width=2)),
            hovertemplate=f"{metric}: %{{x}}<br>Logs: %{{y}}<extra></extra>",
        ))
        if not v.empty:
            for q, label, dash in [(0.5, "Median", "solid"), (0.9, "90th pct", "dash")]:
                fig.add_vline(x=v.quantile(q), line=dict(color=THEME["muted"], width=1.5, dash=dash),
                              annotation_text=f"{label} {v.quantile(q):,.1f}", annotation_position="top",
                              annotation_font=dict(size=11, color=THEME["muted"]))
        fig.update_layout(
            template=THEME["template"], height=round(450 * THEME["height"]), bargap=0, showlegend=False,
            margin=dict(l=60, r=20, t=50, b=40), xaxis_title=metric, yaxis_title="Logs",
        )
        return fig

    return (
        PALETTE,
        make_fleet_histogram,
        make_fleet_trend_figure,
        make_map_figure,
        make_path_figure,
        make_telemetry_figure,
        plot_distance_vs_rssi,
        readout_frame,
    )


@app.cell
def _(json, mo):
    # User-defined fields are saved next to the notebook so they persist between sessions
    CUSTOM_FIELDS_FILE = mo.notebook_dir() / "drone_custom_fields.json"
    _saved = json.loads(CUSTOM_FIELDS_FILE.read_text()) if CUSTOM_FIELDS_FILE.exists() else []

    get_specs, set_specs = mo.state(_saved)
    get_form_msg, set_form_msg = mo.state(None)
    # Time (s) selected by clicking the telemetry plot or dragging the scrubber
    get_line, set_line = mo.state(None)
    return (
        CUSTOM_FIELDS_FILE,
        get_form_msg,
        get_line,
        get_specs,
        set_form_msg,
        set_line,
        set_specs,
    )


@app.cell
def _(CUSTOM_FIELDS_FILE, get_specs, json):
    if get_specs() or CUSTOM_FIELDS_FILE.exists():
        CUSTOM_FIELDS_FILE.write_text(json.dumps(get_specs(), indent=2))
    return


@app.cell
def _(json, mo):
    # Telemetry plot choices (topics, variables, X axis), saved next to the notebook so they survive
    # restarts and switching logs. Read directly rather than through mo.state, so picking a variable
    # doesn't re-create the selector you're typing in.
    PLOT_SELECTION_FILE = mo.notebook_dir() / "drone_plot_selection.json"

    def load_plot_selection():
        try:
            return json.loads(PLOT_SELECTION_FILE.read_text())
        except (OSError, ValueError):
            return {}

    # Named plot layouts ({name: plot choices}), saved next to the notebook. Loading one writes its choices into
    # the plot selection file and bumps layout_rev: every selector cell reads layout_rev, so they're re-created
    # from the file with the layout's values.
    PLOT_LAYOUTS_FILE = mo.notebook_dir() / "drone_plot_layouts.json"
    # The plot choices a layout keeps (the keys in the plot selection file)
    LAYOUT_KEYS = ("topics", "variables", "log_scale", "x_axis", "x_log", "plot_style", "invalid_highlights",
                   "stacked", "multi_y")

    def load_plot_layouts():
        try:
            layouts = json.loads(PLOT_LAYOUTS_FILE.read_text())
            return layouts if isinstance(layouts, dict) else {}
        except (OSError, ValueError):
            return {}

    get_layouts, set_layouts = mo.state(load_plot_layouts())
    get_layout_rev, set_layout_rev = mo.state(0)
    get_active_layout, set_active_layout = mo.state(None)
    get_layout_msg, set_layout_msg = mo.state("")
    return (
        LAYOUT_KEYS,
        PLOT_LAYOUTS_FILE,
        PLOT_SELECTION_FILE,
        get_active_layout,
        get_layout_msg,
        get_layout_rev,
        get_layouts,
        load_plot_selection,
        set_active_layout,
        set_layout_msg,
        set_layout_rev,
        set_layouts,
    )


@app.cell
def _(mo):
    _default_dir = mo.notebook_dir() / "logs" / "drone"
    log_dir_input = mo.ui.text(
        value=str(_default_dir if _default_dir.is_dir() else mo.notebook_dir()),
        label="Log directory",
        full_width=True,
    )
    rescan_btn = mo.ui.button(label="↻ Rescan")
    return log_dir_input, rescan_btn


@app.cell
def _(Path, datetime, is_dataflash, log_dir_input, mo, rescan_btn):
    rescan_btn  # re-run this cell when Rescan is clicked
    log_dir = Path(log_dir_input.value).expanduser()
    if not log_dir.is_absolute():
        log_dir = mo.notebook_dir() / log_dir
    # PX4 .ulg and ArduPilot .bin logs (other .bin files, e.g. firmware images, are skipped by their header)
    _found = sorted(
        [p for p in log_dir.rglob("*") if p.suffix.lower() == ".ulg" or (p.suffix.lower() == ".bin" and is_dataflash(p))],
        key=lambda p: p.stat().st_mtime, reverse=True,
    ) if log_dir.is_dir() else []
    log_options = {
        f"{p.relative_to(log_dir)}  ·  {p.stat().st_size / 1e6:.1f} MB  ·  "
        f"{datetime.fromtimestamp(p.stat().st_mtime):%Y-%m-%d %H:%M}": p
        for p in _found
    }
    # Radio (transmitter) telemetry logs: any CSV whose header has a Time column, e.g. EdgeTX exports
    radio_csv_options = {}
    for _p in sorted(log_dir.rglob("*.csv")) if log_dir.is_dir() else []:
        try:
            with open(_p, encoding="utf-8", errors="replace") as _fh:
                _header = _fh.readline()
        except OSError:
            continue
        if "Time" in _header.split(","):
            radio_csv_options[str(_p.relative_to(log_dir))] = _p
    return log_dir, log_options, radio_csv_options


@app.cell
def _(Path, functools, log_start_utc, np, pd, re):
    RADIO_TOPIC = "radio_log"

    @functools.lru_cache(maxsize=16)
    def _read_radio_csv(path: str, mtime: float):
        raw = pd.read_csv(path)
        stamp = pd.to_datetime((raw["Date"] + " " + raw["Time"]) if "Date" in raw.columns else raw["Time"], errors="coerce")
        keep = stamp.notna().to_numpy()
        raw, stamp = raw[keep].reset_index(drop=True), stamp[keep].reset_index(drop=True)
        cols = {}
        for c in raw.columns:
            if c in ("Date", "Time"):
                continue
            if c == "GPS" and not pd.api.types.is_numeric_dtype(raw[c]):
                # EdgeTX writes the position as one "lat lon" string
                latlon = raw[c].str.split(expand=True)
                if latlon.shape[1] >= 2:
                    cols["GPS lat"] = pd.to_numeric(latlon[0], errors="coerce")
                    cols["GPS lon"] = pd.to_numeric(latlon[1], errors="coerce")
                continue
            values = pd.to_numeric(raw[c], errors="coerce")
            if values.notna().any():  # text columns (flight mode, switch bitmask) can't be plotted
                cols[c] = values
        seconds = (stamp - stamp.iloc[0]).dt.total_seconds().to_numpy()
        return pd.DataFrame(cols).set_index(pd.Index(seconds, name="timestamp_seconds")), stamp.iloc[0]

    def load_radio_csv(path):
        """(DataFrame indexed by seconds since the first row, wall-clock time of the first row). Read-only (cached)."""
        p = Path(path).resolve()
        return _read_radio_csv(str(p), p.stat().st_mtime)

    def _base_name(stem):
        return re.sub(r"[^a-z0-9]", "", re.sub(r"[\W_]*(radio|rc|tx|elrs|crsf|telemetry)$", "", stem.lower()))

    def matching_radio_csv(log_path, options):
        """The option label whose file name matches the log's (ignoring case, punctuation and a '_radio' suffix), else None."""
        target = _base_name(Path(log_path).stem)
        return next((label for label, p in options.items() if _base_name(p.stem) == target), None)

    def rc_match_offset(dfs, radio, dt=0.1, sticks=4):
        """(offset s, match score 0-1) that best lines up the radio's CHn(us) with PX4's input_rc values[n-1],
        found by cross-correlating the stick channels. None if there's nothing to match."""
        rc = dfs.get("input_rc")
        if rc is None or len(rc) < 10 or len(radio) < 10:
            return None
        lt = np.arange(rc.index[0], rc.index[-1], dt)
        rt = np.arange(radio.index[0], radio.index[-1], dt)
        total, used = None, 0
        for n in range(1, sticks + 1):
            a, b = f"values[{n - 1}]", f"CH{n}(us)"
            if a not in rc.columns or b not in radio.columns:
                continue
            x = np.interp(lt, rc.index, rc[a].astype(float))
            y = np.interp(rt, radio.index, radio[b].astype(float).fillna(radio[b].median()))
            if x.std() < 5 or y.std() < 5:  # a stick that never moved can't be matched
                continue
            c = np.correlate((x - x.mean()) / x.std(), (y - y.mean()) / y.std(), "full")
            total, used = (c if total is None else total + c), used + 1
        if not used:
            return None
        # Normalise by how many samples overlap at each lag, ignoring lags that overlap less than half the shorter log
        overlap = np.correlate(np.ones(len(lt)), np.ones(len(rt)), "full")
        score = np.where(overlap >= 0.5 * min(len(lt), len(rt)), total / (used * overlap), -np.inf)
        k = int(np.argmax(score))
        # Can slightly exceed 1 on a partial overlap (stds come from the whole logs), so cap it
        return lt[0] - rt[0] + (k - (len(rt) - 1)) * dt, min(1.0, float(score[k]))

    def clock_offset(dfs, radio_start, utc_offset_h):
        """Offset from the radio's wall clock (in UTC+utc_offset_h) and the log's GPS start time, or None."""
        start = log_start_utc(dfs)
        if start is None:
            return None
        radio_utc = pd.Timestamp(radio_start) - pd.Timedelta(hours=utc_offset_h)
        return (radio_utc.tz_localize("UTC") - pd.Timestamp(start)).total_seconds()

    def radio_offset(log_dfs, radio, radio_start, use_sticks=True, use_clock=True, utc_offset_h=0.0):
        """(offset s, how it was found) that moves the radio log onto the ULog's time base: matched RC sticks
        if allowed and good enough, else the radio clock if allowed and the log has GPS time, else 0."""
        offset, how = None, ""
        if use_sticks:
            rc = rc_match_offset(log_dfs, radio)
            if rc is not None and rc[1] >= 0.5:
                offset, how = rc[0], f"matched RC sticks (match {rc[1]:.2f})"
            else:
                how = ("sticks didn't match well enough" if rc else "no RC channels to match") + ", so "
        if offset is None and use_clock:
            clock = clock_offset(log_dfs, radio_start, utc_offset_h)
            if clock is not None:
                offset, how = clock, how + f"used the radio clock (UTC{utc_offset_h:+g} h)"
            else:
                how += "the log has no GPS time, so "
        if offset is None:
            offset, how = 0.0, how + "assumed it started with the log"
        return offset, how

    return RADIO_TOPIC, load_radio_csv, matching_radio_csv, radio_offset


@app.cell
def _(log_options, mo):
    log_picker = mo.ui.dropdown(
        options=log_options,
        value=next(iter(log_options), None),
        label="Log",
        searchable=True,
        full_width=True,
    )
    return (log_picker,)


@app.cell
def _(log_dir, log_dir_input, log_options, log_picker, mo, rescan_btn):
    mo.vstack([
        mo.md("# Drone Log Analyzer"),
        mo.hstack([log_dir_input, rescan_btn], widths=[6, 1], align="end"),
        log_picker if log_options else mo.callout(
            mo.md(f"No `.ulg` or `.bin` logs found in `{log_dir}` (searched recursively). "
                  "Point **Log directory** at a folder of PX4 or ArduPilot logs."),
            kind="warn",
        ),
    ])
    return


@app.cell
def _(
    RADIO_ALIGN_MODES,
    log_options,
    mo,
    radio_align,
    radio_csv_options,
    radio_picker,
    radio_shift,
    radio_status,
    radio_utc_offset,
):
    # Radio log controls, under the log picker
    mo.stop(not log_options or not radio_csv_options)
    mo.vstack([
        mo.hstack(
            [radio_picker]
            + ([radio_align] if radio_picker.value is not None else [])
            + ([radio_utc_offset] if radio_picker.value is not None and radio_align.value != RADIO_ALIGN_MODES[2] else [])
            + ([radio_shift] if radio_picker.value is not None else []),
            justify="start", gap=2, align="end",
        ),
        radio_status if radio_status is not None else mo.md(""),
    ])
    return


@app.cell
def _(add_derived_topics, load_ulog, log_picker, mo, set_line):
    mo.stop(log_picker.value is None)
    with mo.status.spinner(title=f"Loading {log_picker.value.name}…"):
        ulog, raw_dfs = load_ulog(log_picker.value)
        log_dfs = add_derived_topics(raw_dfs, ulog.initial_parameters)
    set_line(None)  # a new log starts with no time selected
    return log_dfs, ulog


@app.cell
def _(datetime, log_picker, matching_radio_csv, mo, radio_csv_options):
    # Most logs have no radio log, so only preselect one whose file name clearly matches the flight
    _none = "None"
    _match = matching_radio_csv(log_picker.value, radio_csv_options) if log_picker.value is not None else None
    radio_picker = mo.ui.dropdown(
        options={_none: None, **radio_csv_options},
        value=_match or _none,
        label="Radio log (CSV)",
        searchable=True,
    )
    RADIO_ALIGN_MODES = ["Match RC sticks (auto)", "Radio clock", "Started with the log"]
    radio_align = mo.ui.dropdown(options=RADIO_ALIGN_MODES, value=RADIO_ALIGN_MODES[0], label="Align by")
    _local = datetime.now().astimezone().utcoffset().total_seconds() / 3600
    radio_utc_offset = mo.ui.number(start=-14, stop=14, step=0.5, value=_local, label="Radio clock UTC offset (h)")
    radio_shift = mo.ui.number(start=-3600, stop=3600, step=0.5, value=0, label="Extra shift (s)")
    return (
        RADIO_ALIGN_MODES,
        radio_align,
        radio_picker,
        radio_shift,
        radio_utc_offset,
    )


@app.cell
def _(
    RADIO_ALIGN_MODES,
    RADIO_TOPIC,
    load_radio_csv,
    log_dfs,
    mo,
    radio_align,
    radio_offset,
    radio_picker,
    radio_shift,
    radio_utc_offset,
):
    # ULog topics + derived topics + the chosen radio log, shifted onto the log's time base
    linked_dfs, radio_status = log_dfs, None
    if radio_picker.value is not None:
        try:
            _radio, _start = load_radio_csv(radio_picker.value)
        except Exception as e:  # not every CSV with a Time column is a radio log
            radio_status = mo.callout(f"Couldn't read {radio_picker.value.name}: {type(e).__name__}: {e}", kind="danger")
        else:
            _offset, _how = radio_offset(
                log_dfs, _radio, _start,
                use_sticks=radio_align.value == RADIO_ALIGN_MODES[0],
                use_clock=radio_align.value != RADIO_ALIGN_MODES[2],
                utc_offset_h=radio_utc_offset.value,
            )
            _offset += radio_shift.value
            _shifted = _radio.set_axis(_radio.index + _offset)
            linked_dfs = {**log_dfs, RADIO_TOPIC: _shifted}
            radio_status = mo.md(
                f"`{RADIO_TOPIC}`: {len(_radio)} rows, {_how}: offset **{_offset:+.1f} s**, "
                f"covering {_shifted.index[0]:.0f}–{_shifted.index[-1]:.0f} s of the log"
            )
    return linked_dfs, radio_status


@app.cell
def _(load_plot_selection, mo):
    # Averaging window for the update_rate topic: longer is smoother, shorter shows brief dropouts
    _windows = {"0.5 s": 0.5, "1 s": 1.0, "2 s": 2.0, "5 s": 5.0, "10 s": 10.0}
    _saved = load_plot_selection().get("rate_window", "2 s")
    rate_window = mo.ui.dropdown(options=_windows, value=_saved if _saved in _windows else "2 s", label="Update-rate window")
    return (rate_window,)


@app.cell
def _(
    MESSAGE_AGE_TOPIC,
    RADIO_TOPIC,
    UPDATE_RATE_TOPIC,
    build_message_age,
    build_update_rate,
    linked_dfs,
    rate_window,
):
    # Message rate (Hz) and message age (s) of every topic, so e.g. input_rc updates can be plotted against link quality
    core_dfs = dict(linked_dfs)
    _rates = build_update_rate(linked_dfs, rate_window.value, own_span={RADIO_TOPIC})
    if _rates is not None:
        core_dfs[UPDATE_RATE_TOPIC] = _rates
    _ages = build_message_age(linked_dfs, own_span={RADIO_TOPIC})
    if _ages is not None:
        core_dfs[MESSAGE_AGE_TOPIC] = _ages
    return (core_dfs,)


@app.cell
def _(
    MESSAGE_AGE_TOPIC,
    RADIO_TOPIC,
    UPDATE_RATE_TOPIC,
    add_derived_topics,
    apply_custom_fields,
    build_message_age,
    build_update_rate,
    load_radio_csv,
    load_ulog,
    matching_radio_csv,
    radio_offset,
):
    def prepare_log(path, specs, radio_csv_options=None, utc_offset_h=0.0, rate_window=2.0):
        """(ULog, topic dict) for a log other than the current one, built the same way: derived topics, the radio
        CSV whose file name matches (aligned automatically), update_rate, message_age and the custom fields."""
        ulog, raw = load_ulog(path)
        out = add_derived_topics(raw, ulog.initial_parameters)
        label = matching_radio_csv(path, radio_csv_options or {})
        if label is not None:
            try:
                radio, start = load_radio_csv(radio_csv_options[label])
                offset, _ = radio_offset(out, radio, start, utc_offset_h=utc_offset_h)
                out[RADIO_TOPIC] = radio.set_axis(radio.index + offset)
            except Exception:  # an unreadable CSV shouldn't stop the comparison
                pass
        for name, frame in ((UPDATE_RATE_TOPIC, build_update_rate(out, rate_window, own_span={RADIO_TOPIC})),
                            (MESSAGE_AGE_TOPIC, build_message_age(out, own_span={RADIO_TOPIC}))):
            if frame is not None:
                out[name] = frame
        out, _ = apply_custom_fields(out, specs)
        return ulog, out

    return (prepare_log,)


@app.cell
def _(apply_custom_fields, core_dfs, get_specs):
    # Full topic dict: ULog topics + built-in derived topics + user-defined fields
    dfs, custom_errors = apply_custom_fields(core_dfs, get_specs())
    return custom_errors, dfs


@app.cell
def _(
    dfs,
    estimator_resets_of,
    failsafe_regions_of,
    gcs_gap_regions_of,
    mode_regions_of,
):
    failsafe_regions = failsafe_regions_of(dfs)
    mode_regions = mode_regions_of(dfs)
    gcs_gap_regions = gcs_gap_regions_of(dfs)
    estimator_resets = estimator_resets_of(dfs)
    return estimator_resets, failsafe_regions, gcs_gap_regions, mode_regions


@app.cell
def _(mo):
    nav = mo.ui.tabs(
        {name: "" for name in ["Overview", "Telemetry & 3D", "Map", "Binned plot", "Custom fields", "Compare logs", "Fleet stats",
                               "Range calc", "Data", "Parameters"]},
        value="Telemetry & 3D",
    )
    return (nav,)


@app.cell
def _(mo):
    theme_toggle = mo.ui.radio(options=["Light", "Dark"], value="Light", inline=True, label="Plot theme")
    # Scales every plot's height; the camera button in a plot's toolbar saves the image at the size shown
    plot_height = mo.ui.slider(50, 300, step=10, value=100, show_value=True, label="Plot height (%)")
    return plot_height, theme_toggle


@app.cell
def _(plot_height, theme_toggle):
    # Colours the figure builders use for text, outlines and reference lines, matched to the plot theme,
    # and the factor every figure's height is multiplied by
    if theme_toggle.value == "Dark":
        THEME = dict(template="matplotlib_dark", fg="white", muted="#cccccc", outline="black",
                     box_fill="rgba(0, 0, 0, 0.6)", gap_text="#f0b429")
    else:
        THEME = dict(template="matplotlib", fg="black", muted="#333333", outline="white",
                     box_fill="rgba(255, 255, 255, 0.7)", gap_text="#a0700a")
    THEME["height"] = plot_height.value / 100
    return (THEME,)


@app.cell
def _(
    dfs,
    estimator_resets,
    gcs_heartbeat_losses,
    gcs_link_table,
    log_picker,
    log_start_utc,
    mo,
    mode_regions,
    pd,
    summarize,
    ulog,
):
    _stats = summarize(dfs, ulog)
    _utc = log_start_utc(dfs)
    _info = ulog.msg_info_dict

    overview_header = mo.md(
        f"**{log_picker.value.name}** · {len(dfs)} topics · "
        f"{_stats.get('Log duration (s)', 0) / 60:.1f} min"
        + (f" · started {_utc:%Y-%m-%d %H:%M} UTC" if _utc else "")
        + (f" · {_info['sys_name']}" if "sys_name" in _info else "")
        + (f" · {_info['ver_hw']}" if "ver_hw" in _info else "")
    )
    _cards = mo.hstack(
        [mo.stat(value=f"{int(v)}" if k in ("Failsafes", "Estimator resets", "GCS connection losses") else f"{v:,.1f}",
                 label=k, bordered=True)
         for k, v in _stats.items() if v == v],
        wrap=True, justify="start", gap=0.5,
    )
    _modes = pd.DataFrame(
        [(name, round(b, 1), round(e, 1), round(e - b, 1)) for b, e, name in mode_regions],
        columns=["Mode", "Start (s)", "End (s)", "Duration (s)"],
    )
    _messages = pd.DataFrame(
        [((m.timestamp - ulog.start_timestamp) / 1e6, m.log_level_str(), m.message) for m in ulog.logged_messages],
        columns=["Time (s)", "Level", "Message"],
    ).round({"Time (s)": 2})
    _sys = pd.DataFrame([(k, str(v)) for k, v in _info.items()], columns=["Key", "Value"])

    _links = gcs_link_table(dfs)
    if _links.empty:
        _gcs = mo.md("*No `telemetry_status` in this log, so there are no MAVLink heartbeat records.*")
    else:
        _losses = pd.DataFrame(
            [(src, round(b, 1), round(e, 1), round(e - b, 1)) for src, b, e in gcs_heartbeat_losses(dfs)],
            columns=["Source", "Lost at (s)", "Regained at (s)", "Duration (s)"],
        )
        _hb = dfs.get("derived_gcs_heartbeat")
        _gcs = mo.vstack([
            mo.hstack([
                mo.md("### GCS MAVLink heartbeat"),
                mo.download(data=lambda: _hb.to_csv().encode(), filename=f"{log_picker.value.stem}_gcs_heartbeat.csv",
                            mimetype="text/csv", label="Download heartbeat log (CSV)") if _hb is not None else mo.md(""),
            ], justify="start", gap=2, align="center"),
            mo.ui.table(_links.round(2), selection=None, pagination=False, show_column_summaries=False),
            mo.md("**Heartbeat losses**") if len(_losses) else mo.md("*No GCS heartbeat losses after the first heartbeat.*"),
            mo.ui.table(_losses, selection=None, page_size=10, show_column_summaries=False) if len(_losses) else mo.md(""),
            mo.md("*`telemetry_status` is logged about once a second per link and flags whether a GCS heartbeat "
                  "arrived within the link timeout, so losses are resolved to ~1 s. Plot "
                  "`derived_gcs_heartbeat` in **Telemetry & 3D** to see them against the flight.*"),
        ])

    overview_page = mo.vstack([
        overview_header,
        _cards,
        mo.hstack([
            mo.vstack([mo.md("### Flight modes"), mo.ui.table(_modes, selection=None, page_size=15)]),
            mo.vstack([mo.md("### Log messages"), mo.ui.table(_messages, selection=None, page_size=15)]),
        ], widths=[2, 3], align="start"),
        _gcs,
        mo.md("### Estimator resets"),
        mo.ui.table(pd.DataFrame([(round(t, 2), ", ".join(what)) for t, what in estimator_resets],
                                 columns=["Time (s)", "Reset"]), selection=None, page_size=10, show_column_summaries=False)
        if estimator_resets else mo.md("*No estimator resets during the log.*"),
        mo.accordion({"System info": mo.ui.table(_sys, selection=None, page_size=25)}),
    ])
    return (overview_page,)


@app.cell
def _(
    MESSAGE_AGE_TOPIC,
    UPDATE_RATE_TOPIC,
    dfs,
    get_layout_rev,
    load_plot_selection,
    mo,
):
    # 1. Topic selector — every 'derived_' topic is grouped under one entry, with update_rate and message_age next to it
    get_layout_rev()  # re-created when a saved layout is loaded
    DERIVED_OPTION = "★ Derived topics"
    derived_topics = sorted(t for t in dfs if t.startswith("derived_"))
    _timing = [t for t in (UPDATE_RATE_TOPIC, MESSAGE_AGE_TOPIC) if t in dfs]
    topic_options = (([DERIVED_OPTION] if derived_topics else []) + _timing
                     + sorted(t for t in dfs if not t.startswith("derived_") and t not in _timing))
    _saved = load_plot_selection().get("topics", [DERIVED_OPTION])
    topic_selector = mo.ui.multiselect(
        options=topic_options,
        value=[t for t in _saved if t in topic_options],
        label="1. Topics",
        full_width=True,
    )
    return DERIVED_OPTION, derived_topics, topic_options, topic_selector


@app.cell
def _(
    DERIVED_OPTION,
    derived_topics,
    dfs,
    get_layout_rev,
    load_plot_selection,
    mo,
    topic_selector,
):
    # 2. Variable selector — options are "topic -> column" strings
    get_layout_rev()  # re-created when a saved layout is loaded
    selected_topics = []
    for sel_topic in topic_selector.value:
        selected_topics += derived_topics if sel_topic == DERIVED_OPTION else [sel_topic]
    variable_options = [
        f"{sel_topic} -> {col}"
        for sel_topic in selected_topics
        for col in dfs[sel_topic].columns
        if not col.startswith("timestamp")
    ]
    _saved = load_plot_selection().get("variables", [
        "derived_home_distance -> horizontal_m", "derived_home_distance -> height_m", "derived_speed -> ground_speed_kmh",
    ])
    header_selector = mo.ui.multiselect(
        options=variable_options,
        value=[v for v in _saved if v in variable_options],
        label="2. Variables to plot",
        full_width=True,
    )
    return header_selector, variable_options


@app.cell
def _(
    estimator_resets,
    failsafe_regions,
    gcs_gap_regions,
    get_layout_rev,
    load_plot_selection,
    mo,
    set_line,
):
    get_layout_rev()  # re-created when a saved layout is loaded
    _saved = load_plot_selection()
    failsafe_toggle = mo.ui.checkbox(label=f"Failsafes ({len(failsafe_regions)})", value=bool(failsafe_regions))
    gcs_gap_toggle = mo.ui.checkbox(label=f"GCS heartbeat gaps ({len(gcs_gap_regions)})", value=bool(gcs_gap_regions))
    reset_toggle = mo.ui.checkbox(label=f"Estimator resets ({len(estimator_resets)})", value=bool(estimator_resets))
    modes_toggle = mo.ui.checkbox(label="Flight modes", value=True)
    stack_toggle = mo.ui.checkbox(label="Separate panels", value=bool(_saved.get("stacked", False)))
    multi_y_toggle = mo.ui.checkbox(label="Separate Y scales", value=bool(_saved.get("multi_y", False)))
    color_by = mo.ui.dropdown(
        options=["Solid", "Time", "Height", "Ground speed (km/h)", "Horizontal distance (m)", "Tilt (deg)",
                 "First plotted variable"],
        value="Ground speed (km/h)",
        label="Colour path by",
    )
    cone_slider = mo.ui.slider(0, 200, step=10, value=60, label="Orientation cones", show_value=True)
    show_path_toggle = mo.ui.checkbox(label="Show 3D path", value=False)
    clear_btn = mo.ui.button(label="Clear marker", on_click=lambda _: set_line(None))
    return (
        clear_btn,
        color_by,
        cone_slider,
        failsafe_toggle,
        gcs_gap_toggle,
        modes_toggle,
        multi_y_toggle,
        reset_toggle,
        show_path_toggle,
        stack_toggle,
    )


@app.cell
def _(dfs, get_layout_rev, load_plot_selection, mo):
    # X axis for the telemetry plot: time, or any other variable (derived topics listed first)
    get_layout_rev()  # re-created when a saved layout is loaded
    TIME_AXIS = "Time (s)"
    _topics = sorted(t for t in dfs if t.startswith("derived_")) + sorted(t for t in dfs if not t.startswith("derived_"))
    x_axis_options = [TIME_AXIS] + [f"{t} -> {c}" for t in _topics for c in dfs[t].columns if not c.startswith("timestamp")]
    _saved = load_plot_selection().get("x_axis", TIME_AXIS)
    x_axis = mo.ui.dropdown(
        options=x_axis_options,
        value=_saved if _saved in x_axis_options else TIME_AXIS,
        label="X axis",
        searchable=True,
    )
    x_log_toggle = mo.ui.checkbox(label="Log X axis", value=bool(load_plot_selection().get("x_log", False)))
    _styles = {"Lines": "lines", "Scatter": "markers", "Lines + points": "lines+markers"}
    _saved_style = load_plot_selection().get("plot_style", "Lines")
    plot_style = mo.ui.dropdown(options=_styles, value=_saved_style if _saved_style in _styles else "Lines", label="Style")
    return TIME_AXIS, plot_style, x_axis, x_axis_options, x_log_toggle


@app.cell
def _(dfs, get_layout_rev, load_plot_selection, mo, validity_options):
    # Validity flags to shade on the telemetry plot while they say "invalid"
    get_layout_rev()  # re-created when a saved layout is loaded
    invalid_options = validity_options(dfs)
    _saved = load_plot_selection().get("invalid_highlights", ["manual_control_setpoint -> valid"])
    invalid_selector = mo.ui.multiselect(
        options=invalid_options,
        value=[v for v in _saved if v in invalid_options],
        label="Highlight when invalid",
    )
    return invalid_options, invalid_selector


@app.cell
def _(get_layout_rev, header_selector, load_plot_selection, mo):
    # Per-variable log scale: the options are just the variables currently plotted
    get_layout_rev()  # re-created when a saved layout is loaded
    _saved = load_plot_selection().get("log_scale", [])
    log_scale_selector = mo.ui.multiselect(
        options=header_selector.value,
        value=[v for v in _saved if v in header_selector.value],
        label="Log scale",
    )
    return (log_scale_selector,)


@app.cell
def _(
    PLOT_SELECTION_FILE,
    TIME_AXIS,
    header_selector,
    hist_agg,
    hist_bin_var,
    hist_by_count,
    hist_chart,
    hist_extra_vars,
    hist_flip_x,
    hist_min_samples,
    hist_std_panel,
    hist_thresh_var,
    hist_threshold,
    hist_value_var,
    invalid_options,
    invalid_selector,
    json,
    load_plot_selection,
    log_scale_selector,
    multi_y_toggle,
    plot_style,
    rate_window,
    stack_toggle,
    topic_options,
    topic_selector,
    variable_options,
    x_axis,
    x_axis_options,
    x_log_toggle,
):
    # Save the plot choices whenever they change. Saved entries this log doesn't offer are kept,
    # so opening a log without e.g. telemetry_status[2] doesn't forget it for the next log.
    _saved = load_plot_selection()

    def _merge(key, value, options):
        return list(value) + [v for v in _saved.get(key, []) if v not in options and v not in value]

    _x_saved = _saved.get("x_axis", TIME_AXIS)
    _new = {
        **_saved,  # keep choices saved by other cells (e.g. Compare logs)
        "topics": _merge("topics", topic_selector.value, topic_options),
        "variables": _merge("variables", header_selector.value, variable_options),
        # Variables not plotted right now keep their log setting for when they're plotted again
        "log_scale": _merge("log_scale", log_scale_selector.value, header_selector.value),
        # Time is the fallback when the saved X axis isn't in this log: don't let the fallback overwrite it
        "x_axis": _x_saved if x_axis.value == TIME_AXIS and _x_saved not in x_axis_options else x_axis.value,
        "x_log": x_log_toggle.value,
        "plot_style": plot_style.selected_key,
        "rate_window": rate_window.selected_key,
        "invalid_highlights": _merge("invalid_highlights", invalid_selector.value, invalid_options),
        "stacked": stack_toggle.value,
        "multi_y": multi_y_toggle.value,
        # A log without the saved histogram variables shows none; keep the saved ones for the next log
        "hist_bin": hist_bin_var.value or _saved.get("hist_bin"),
        "hist_value": hist_value_var.value or _saved.get("hist_value"),
        "hist_agg": hist_agg.value,
        "hist_chart": hist_chart.value,
        "hist_by_count": hist_by_count.value,
        "hist_extra": _merge("hist_extra", hist_extra_vars.value, hist_extra_vars.options),
        "hist_std_panel": hist_std_panel.value,
        "hist_min_samples": hist_min_samples.value,
        "hist_threshold": hist_threshold.value,
        "hist_flip_x": hist_flip_x.value,
        "hist_thresh_var": hist_thresh_var.value,
    }
    if _new != _saved:
        PLOT_SELECTION_FILE.write_text(json.dumps(_new, indent=2))
    return


@app.cell
def _(get_active_layout, get_layout_msg, get_layouts, mo):
    # Saved plot layouts: pick one to load it, or save the current plot under a name
    _names = sorted(get_layouts(), key=str.lower)
    _active = get_active_layout()
    layout_picker = mo.ui.dropdown(options=_names, value=_active if _active in _names else None,
                                   label="Plot layout", searchable=True)
    layout_load_btn = mo.ui.run_button(label="Reload", disabled=not _names,
                                       tooltip="Load the picked layout again, undoing changes since")
    layout_delete_btn = mo.ui.run_button(label="Delete", kind="danger", disabled=not _names,
                                         tooltip="Delete the picked layout")
    layout_name = mo.ui.text(value=_active or "", placeholder="Layout name", label="Save current plot as")
    layout_save_btn = mo.ui.run_button(label="Save layout", tooltip="Save, or overwrite a layout with the same name")
    _msg = get_layout_msg()
    layout_controls = mo.hstack(
        [layout_picker, layout_load_btn, layout_delete_btn, mo.md("&nbsp;"), layout_name, layout_save_btn]
        + ([mo.md(_msg)] if _msg else []),
        justify="start", gap=1, align="end",
    )
    return (
        layout_controls,
        layout_delete_btn,
        layout_load_btn,
        layout_name,
        layout_picker,
        layout_save_btn,
    )


@app.cell
def _(
    LAYOUT_KEYS,
    PLOT_SELECTION_FILE,
    get_active_layout,
    get_layouts,
    json,
    layout_load_btn,
    layout_picker,
    load_plot_selection,
    set_active_layout,
    set_layout_msg,
    set_layout_rev,
):
    # Load a layout when it's picked (or Reload is clicked): write its choices into the plot selection file,
    # then bump layout_rev so the selectors are re-created from it
    _name = layout_picker.value
    if _name and (layout_load_btn.value or _name != get_active_layout()):
        _layout = get_layouts().get(_name)
        if _layout is not None:
            _sel = load_plot_selection()
            _sel.update({k: _layout[k] for k in LAYOUT_KEYS if k in _layout})
            PLOT_SELECTION_FILE.write_text(json.dumps(_sel, indent=2))
            set_active_layout(_name)
            set_layout_msg(f"Loaded **{_name}**.")
            set_layout_rev(lambda r: r + 1)
    return


@app.cell
def _(
    PLOT_LAYOUTS_FILE,
    get_layouts,
    header_selector,
    invalid_selector,
    json,
    layout_name,
    layout_save_btn,
    log_scale_selector,
    multi_y_toggle,
    plot_style,
    set_active_layout,
    set_layout_msg,
    set_layouts,
    stack_toggle,
    topic_selector,
    x_axis,
    x_log_toggle,
):
    # Save the current plot choices as a named layout (same name = overwrite)
    if layout_save_btn.value:
        _name = layout_name.value.strip()
        if not _name:
            set_layout_msg("*Type a name for the layout first.*")
        elif not header_selector.value:
            set_layout_msg("*Pick some variables to plot first.*")
        else:
            _layouts = dict(get_layouts())
            _existed = _name in _layouts
            _layouts[_name] = {
                "topics": list(topic_selector.value),
                "variables": list(header_selector.value),
                "log_scale": list(log_scale_selector.value),
                "x_axis": x_axis.value,
                "x_log": x_log_toggle.value,
                "plot_style": plot_style.selected_key,
                "invalid_highlights": list(invalid_selector.value),
                "stacked": stack_toggle.value,
                "multi_y": multi_y_toggle.value,
            }
            PLOT_LAYOUTS_FILE.write_text(json.dumps(_layouts, indent=2))
            set_layouts(_layouts)
            set_active_layout(_name)
            set_layout_msg(f"{'Updated' if _existed else 'Saved'} **{_name}** "
                           f"({len(header_selector.value)} variables).")
    return


@app.cell
def _(
    PLOT_LAYOUTS_FILE,
    get_layouts,
    json,
    layout_delete_btn,
    layout_picker,
    set_active_layout,
    set_layout_msg,
    set_layouts,
):
    # Delete the picked layout (the current plot is left as it is)
    if layout_delete_btn.value and layout_picker.value:
        _layouts = {k: v for k, v in get_layouts().items() if k != layout_picker.value}
        PLOT_LAYOUTS_FILE.write_text(json.dumps(_layouts, indent=2))
        set_layouts(_layouts)
        set_active_layout(None)
        set_layout_msg(f"Deleted **{layout_picker.value}**.")
    return


@app.cell
def _(get_line, mo, set_line, ulog):
    # Scrubber kept in sync with clicks on the telemetry plot (both write the same state)
    _duration = (ulog.last_timestamp - ulog.start_timestamp) / 1e6
    time_slider = mo.ui.slider(
        start=0.0,
        stop=round(_duration, 2),
        step=0.05,
        value=min(max(get_line() or 0.0, 0.0), round(_duration, 2)),
        debounce=True,
        show_value=True,
        include_input=True,
        on_change=set_line,
        label="Selected time (s)",
        full_width=True,
    )
    return (time_slider,)


@app.cell
def _(
    TIME_AXIS,
    dfs,
    estimator_resets,
    failsafe_regions,
    failsafe_toggle,
    gcs_gap_regions,
    gcs_gap_toggle,
    get_line,
    header_selector,
    invalid_regions_of,
    invalid_selector,
    log_picker,
    log_scale_selector,
    make_telemetry_figure,
    mo,
    mode_regions,
    modes_toggle,
    multi_y_toggle,
    np,
    plot_style,
    reset_toggle,
    stack_toggle,
    x_axis,
    x_log_toggle,
):
    _log = [v for v in log_scale_selector.value if v in header_selector.value]
    # One shared axis can't be log for some lines and linear for others: split into panels when they're mixed
    # (separate Y scales give each variable its own axis, so they can mix there)
    _split = (bool(_log) and not stack_toggle.value and not multi_y_toggle.value
              and not set(header_selector.value) <= set(_log))
    _notes = ["Mixed log and linear variables, so each is drawn in its own panel."] if _split else []
    for _sel in _log:
        _v = dfs[_sel.split(" -> ")[0]][_sel.split(" -> ")[1]].to_numpy(dtype=float)
        _v = _v[np.isfinite(_v)]
        _hidden = (_v <= 0).mean() if len(_v) else 0
        if _hidden:
            _notes.append(f"`{_sel}`: {_hidden:.0%} of values are ≤ 0 and can't be shown on a log scale.")
    if x_log_toggle.value and header_selector.value:
        if x_axis.value == TIME_AXIS:
            _first = header_selector.value[0].split(" -> ")
            _x, _name = dfs[_first[0]].index.to_numpy(dtype=float), "Time"
        else:
            _x, _name = dfs[x_axis.value.split(" -> ")[0]][x_axis.value.split(" -> ")[1]].to_numpy(dtype=float), f"`{x_axis.value}`"
        _x = _x[np.isfinite(_x)]
        if len(_x) and (_x <= 0).any():
            _notes.append(f"X axis: {_name} has {(_x <= 0).mean():.0%} of values ≤ 0, hidden on a log scale.")
    log_scale_note = mo.md("  \n".join(f"*{n}*" for n in _notes))

    _invalid = invalid_regions_of(dfs, invalid_selector.value)
    _counts = {}
    for _b, _e, _flag in _invalid:
        _n, _total = _counts.get(_flag, (0, 0.0))
        _counts[_flag] = (_n + 1, _total + _e - _b)
    invalid_note = mo.md("  \n".join(
        f"`{_flag}`: " + (f"invalid {_counts[_flag][0]}×, {_counts[_flag][1]:.1f} s in total" if _flag in _counts
                          else "valid throughout")
        for _flag in invalid_selector.value
    ))

    if header_selector.value:
        telemetry_fig = make_telemetry_figure(
            dfs,
            header_selector.value,
            sel_t=get_line(),
            failsafes=failsafe_regions if failsafe_toggle.value else (),
            modes=mode_regions if modes_toggle.value else (),
            stacked=stack_toggle.value or _split,
            x_sel=None if x_axis.value == TIME_AXIS else x_axis.value,
            gcs_gaps=gcs_gap_regions if gcs_gap_toggle.value else (),
            log_vars=_log,
            x_log=x_log_toggle.value,
            style=plot_style.value,
            invalids=_invalid,
            title=log_picker.value.name,
            multi_y=multi_y_toggle.value,
            resets=estimator_resets if reset_toggle.value else (),
        )
        plot_output = mo.ui.plotly(telemetry_fig)
    else:
        telemetry_fig = None
        plot_output = mo.md("*Pick topics and variables above to plot them. Click the plot to mark that moment on the 3D path.*")
    return invalid_note, log_scale_note, plot_output, telemetry_fig


@app.cell
def _(mo, plot_output, set_line, telemetry_fig):
    # Clicking (or box-selecting) on the telemetry plot moves the marker to that time.
    # The time comes from the clicked trace's customdata, so this works whatever the X axis is.
    if isinstance(plot_output, mo.ui.plotly) and plot_output.value:
        _point = plot_output.value[-1]
        _curve, _idx = _point.get("curveNumber"), _point.get("pointIndex")
        if _curve is not None and _idx is not None and telemetry_fig.data[_curve].customdata is not None:
            set_line(float(telemetry_fig.data[_curve].customdata[_idx]))
        elif _point.get("x") is not None:
            set_line(float(_point["x"]))
    return


@app.cell
def _(
    color_by,
    cone_slider,
    dfs,
    get_line,
    header_selector,
    make_path_figure,
    mo,
    show_path_toggle,
):
    if not show_path_toggle.value:
        # Hidden by default: skip building the (heavy) 3D figure until it's asked for
        path_output = None
    elif "vehicle_local_position" not in dfs:
        path_output = mo.callout("This log has no `vehicle_local_position`, so there is no 3D path.", kind="warn")
    else:
        _first = header_selector.value[0] if header_selector.value else None
        path_output = mo.ui.plotly(make_path_figure(
            dfs,
            sel_t=get_line(),
            color_by=color_by.value,
            n_cones=cone_slider.value,
            color_series=(_first, dfs[_first.split(" -> ")[0]][_first.split(" -> ")[1]]) if _first else None,
        ))
    return (path_output,)


@app.cell
def _(dfs, get_line, header_selector, mo, mode_regions, readout_frame):
    readout_view = (
        mo.md("*No time selected — click the telemetry plot or drag the time slider.*")
        if get_line() is None
        else mo.ui.table(readout_frame(dfs, get_line(), header_selector.value, mode_regions),
                         selection=None, pagination=False, show_column_summaries=False,
                         show_data_types=False, show_download=False, show_search=False)
    )
    return (readout_view,)


@app.cell
def _(mo):
    msg_flight_only = mo.ui.checkbox(label="Only in flight", value=True)
    return (msg_flight_only,)


@app.cell
def _(THEME, dfs, get_line, mo, msg_flight_only, ulog, window_regions):
    import html as _html

    # ULog text messages (PX4 mavlink_log / ArduPilot MSG) as a scrolling chat-style feed. The latest message at or
    # before the selected time is outlined, so it follows clicks on the plot and the time slider.
    _LEVEL_COLORS = {
        "EMERGENCY": "#d62728", "ALERT": "#d62728", "CRITICAL": "#d62728", "ERROR": "#d62728",
        "WARNING": "#f0a020", "NOTICE": "#1f77b4", "INFO": "#2ca02c", "DEBUG": "#7f7f7f",
    }
    _PAD_S = 2.0  # arming / takeoff / landing messages land right at the edge of the flight window

    _all = [((m.timestamp - ulog.start_timestamp) / 1e6, m.log_level_str(), m.message) for m in ulog.logged_messages]
    if msg_flight_only.value:
        _regions, _what = window_regions(dfs, "flight")
        _msgs = [m for m in _all if any(b - _PAD_S <= m[0] <= e + _PAD_S for b, e in _regions)]
        _scope = f"{len(_msgs)} of {len(_all)} messages ({_what})"
    else:
        _msgs, _scope = _all, f"{len(_all)} messages"

    _sel = get_line()
    _current = max((i for i, m in enumerate(_msgs) if _sel is not None and m[0] <= _sel), default=None)

    def _bubble(i, t, level, text):
        color = _LEVEL_COLORS.get(level.upper(), "#7f7f7f")
        ring = f"box-shadow: 0 0 0 2px {THEME['fg']};" if i == _current else ""
        return (
            f'<div style="display:flex; flex-direction:column; align-items:flex-start; margin:6px 0;">'
            f'<div style="font-size:11px; color:{THEME["muted"]}; margin:0 0 2px 4px;">'
            f'{t:.2f} s · <span style="color:{color}; font-weight:600;">{_html.escape(level)}</span></div>'
            f'<div style="max-width:90%; padding:6px 10px; border-radius:12px 12px 12px 3px; '
            f'background:{color}26; border-left:3px solid {color}; color:{THEME["fg"]}; {ring} '
            f'white-space:pre-wrap; word-break:break-word; font-size:13px;">{_html.escape(text)}</div></div>'
        )

    _body = "".join(_bubble(i, *m) for i, m in enumerate(_msgs)) or (
        f'<div style="color:{THEME["muted"]}; font-style:italic; padding:8px;">No messages.</div>')
    messages_view = mo.vstack([
        mo.hstack([mo.md(f"### Log messages · {_scope}"), msg_flight_only], justify="start", gap=2, align="center"),
        mo.Html(
            f'<div style="max-height:360px; overflow-y:auto; padding:4px 10px; border:1px solid {THEME["muted"]}55; '
            f'border-radius:10px;">{_body}</div>'
        ),
    ])
    return (messages_view,)


@app.cell
def _(
    UPDATE_RATE_TOPIC,
    clear_btn,
    color_by,
    cone_slider,
    failsafe_toggle,
    gcs_gap_toggle,
    header_selector,
    invalid_note,
    invalid_selector,
    layout_controls,
    log_scale_note,
    log_scale_selector,
    messages_view,
    mo,
    modes_toggle,
    multi_y_toggle,
    path_output,
    plot_output,
    plot_style,
    rate_window,
    readout_view,
    reset_toggle,
    show_path_toggle,
    stack_toggle,
    time_slider,
    topic_selector,
    x_axis,
    x_log_toggle,
):
    _readout = mo.vstack([mo.md("### At selected time"), readout_view])
    if path_output is None:
        _path_row = [mo.hstack([show_path_toggle], justify="start"), _readout]
    else:
        _path_row = [
            mo.hstack([show_path_toggle, color_by, cone_slider], justify="start", gap=2, align="center"),
            mo.hstack([path_output, _readout], widths=[3, 1], align="start"),
        ]
    telemetry_page = mo.vstack([
        layout_controls,
        mo.hstack([topic_selector, header_selector], widths=[1, 2], align="start"),
        mo.hstack([x_axis, x_log_toggle, plot_style, failsafe_toggle, gcs_gap_toggle, reset_toggle, modes_toggle, stack_toggle,
                   multi_y_toggle, clear_btn],
                  justify="start", gap=2, align="center"),
        # The rate window only matters once update_rate is in use
        mo.hstack(([log_scale_selector, log_scale_note] if header_selector.value else [])
                  + ([rate_window] if UPDATE_RATE_TOPIC in topic_selector.value
                     or any(v.startswith(f"{UPDATE_RATE_TOPIC} -> ") for v in header_selector.value) else []),
                  justify="start", gap=2, align="center"),
        mo.hstack([invalid_selector, invalid_note], justify="start", gap=2, align="center"),
        time_slider,
        plot_output,
        *_path_row,
        messages_view,
    ])
    return (telemetry_page,)


@app.cell
def _(dfs, get_line, go, make_map_figure, mo, readout_view, time_slider):
    if not hasattr(go, "Scattermap"):
        _map = mo.callout("The map needs plotly ≥ 5.24 (`pip install -U plotly`).", kind="warn")
    elif "vehicle_global_position" not in dfs and "vehicle_gps_position" not in dfs:
        _map = mo.callout("This log has no GPS / global position.", kind="warn")
    else:
        _map = make_map_figure(dfs, get_line())
    map_page = mo.vstack([
        time_slider,
        mo.hstack([_map, mo.vstack([mo.md("### At selected time"), readout_view])], widths=[3, 1], align="start"),
    ])
    return (map_page,)


@app.cell
def _(
    apply_custom_fields,
    core_dfs,
    custom_topic_name,
    get_specs,
    mo,
    re,
    set_form_msg,
    set_specs,
):
    def _submit(value):
        if not value:
            return
        name = re.sub(r"\W+", "_", (value["name"] or "").strip()).strip("_")
        expr = (value["expr"] or "").strip()
        if not name or not value["topic"] or not expr:
            set_form_msg(("warn", "Fill in a name, a base topic and an expression."))
            return
        spec = {"name": name, "topic": value["topic"], "expr": expr}
        others = [s for s in get_specs() if s["name"] != name]
        _, errors = apply_custom_fields(core_dfs, others + [spec])
        if name in errors:
            set_form_msg(("danger", f"`{name}` could not be evaluated — {errors[name]}"))
            return
        set_specs(others + [spec])
        set_form_msg(("success", f"Saved `{name}` → plot it from **{custom_topic_name(spec['topic'])} -> {name}** "
                                 "(under ★ Derived topics)."))

    field_form = mo.ui.dictionary({
        "name": mo.ui.text(label="Field name", placeholder="e.g. ground_speed_kmh"),
        "topic": mo.ui.dropdown(options=sorted(core_dfs), value="vehicle_local_position" if "vehicle_local_position" in core_dfs else None,
                                label="Base topic (sets the time base)", searchable=True),
        "expr": mo.ui.text_area(label="Expression", placeholder="sqrt(vx**2 + vy**2) * 3.6", full_width=True, rows=3),
    }).form(submit_button_label="Add / update field", on_change=_submit, bordered=True)
    return (field_form,)


@app.cell
def _(core_dfs, mo):
    helper_topic = mo.ui.dropdown(options=sorted(core_dfs), value="vehicle_local_position" if "vehicle_local_position" in core_dfs else None,
                                  label="Show variables for topic", searchable=True)
    return (helper_topic,)


@app.cell
def _(get_specs, mo, set_form_msg, set_specs):
    remove_select = mo.ui.multiselect(options=[s["name"] for s in get_specs()], label="Fields to remove")
    remove_btn = mo.ui.button(
        label="Remove selected",
        kind="danger",
        on_click=lambda _: (
            set_specs([s for s in get_specs() if s["name"] not in remove_select.value]),
            set_form_msg(("neutral", f"Removed {', '.join(remove_select.value) or 'nothing'}.")),
        ),
    )
    return remove_btn, remove_select


@app.cell
def _(
    core_dfs,
    custom_errors,
    custom_topic_name,
    field_form,
    get_form_msg,
    get_specs,
    helper_topic,
    mo,
    pd,
    remove_btn,
    remove_select,
    safe_name,
):
    _msg = get_form_msg()
    _specs = pd.DataFrame(
        [(s["name"], custom_topic_name(s["topic"]), s["expr"], custom_errors.get(s["name"], "✓ ok")) for s in get_specs()],
        columns=["Field", "Topic", "Expression", "Status (this log)"],
    )
    _vars = (
        pd.DataFrame([(safe_name(c), c, str(core_dfs[helper_topic.value][c].dtype))
                      for c in core_dfs[helper_topic.value].columns], columns=["Variable", "Column", "Type"])
        if helper_topic.value else pd.DataFrame()
    )
    custom_page = mo.vstack([
        mo.md("""
    ### Add a field that isn't in the log
    Fields are computed from a **base topic**: its columns are available as variables
    (`q[0]` → `q_0`), and the result is a new column on that topic's timestamps. New fields appear under
    **★ Derived topics** in the telemetry selector, work in every tab, are re-computed for any log you open,
    and are saved to `drone_custom_fields.json`.

    | Available | Meaning |
    |---|---|
    | `col("topic", "column")` | any other topic's column, aligned to the base topic's time |
    | `t` | time in seconds |
    | `diff(x)` / `integrate(x)` / `smooth(x, seconds)` | d/dt, cumulative ∫dt, rolling mean |
    | `sqrt abs sin cos tan arctan2 hypot deg rad wrap180 clip where log10 exp minimum maximum pi np` | maths |

    **Examples** — base `vehicle_local_position`: `hypot(x, y)` (horizontal distance from the EKF origin),
    `diff(-z)` (climb rate) · base `battery_status`: `voltage_v * current_a` · base `input_rc`:
    `col("derived_home_distance", "horizontal_m") / 1000` (km from home at each RC sample)
    """),
        mo.hstack([field_form, mo.vstack([helper_topic, mo.ui.table(_vars, selection=None, page_size=12, show_column_summaries=False)])],
                  widths=[3, 2], align="start"),
        mo.callout(mo.md(_msg[1]), kind=_msg[0]) if _msg else mo.md(""),
        mo.md("### Your fields"),
        mo.ui.table(_specs, selection=None, show_column_summaries=False) if len(_specs) else mo.md("*None yet.*"),
        mo.hstack([remove_select, remove_btn], justify="start", align="end") if len(_specs) else mo.md(""),
    ])
    return (custom_page,)


@app.cell
def _(THEME, go, make_subplots, np, pd):
    # ---- Log comparison -------------------------------------------------------------
    # Logs run for different lengths, mostly because of time spent on the ground. So each log is first cut to a
    # comparison window (in flight / armed / whole log) and compared on things that don't depend on its length:
    # RMS, percentiles, normalised distributions, and curves against % of the window.
    _COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
               "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94"]
    COMPARE_WINDOWS = {"In flight": "flight", "While armed": "armed", "Whole log": "all"}
    COMPARE_METRICS = ["RMS", "Mean", "Std", "Median |x|", "95th pct |x|", "Max |x|"]

    def compare_color(i):
        return _COLORS[i % len(_COLORS)]

    def _step_regions(state, t_end):
        """[(start, end)] where a step-held boolean series is True; its last state holds until t_end."""
        t, v = state.index.to_numpy(dtype=float), state.to_numpy(dtype=bool)
        if not len(t):
            return []
        change = np.flatnonzero(np.diff(v.astype(np.int8)) != 0) + 1
        starts, ends = np.concatenate(([0], change)), np.concatenate((change, [len(t)]))
        bounds = np.append(t, max(t_end, t[-1]))
        return [(bounds[s], bounds[e]) for s, e in zip(starts, ends) if v[s]]

    def window_regions(dfs, kind):
        """([(start, end)], what was used) for a COMPARE_WINDOWS value. "flight" falls back to armed time
        when the log has no land detector, and "armed" to the whole log when it has no arming state."""
        t_end = max((df.index.max() for df in dfs.values() if len(df)), default=0.0)
        if kind == "flight":
            land = dfs.get("vehicle_land_detected")
            if land is not None and "landed" in land.columns and len(land):
                return _step_regions(~land["landed"].astype(bool), t_end), "in flight"
            kind = "armed"
        if kind == "armed":
            armed = dfs.get("actuator_armed")
            if armed is not None and "armed" in armed.columns and len(armed):
                return _step_regions(armed["armed"].astype(bool), t_end), "armed"
        return [(0.0, t_end)], "whole log"

    # Which setpoint rates decide whether an attitude error sample is "during a setpoint change"
    _SP_AXES = {"roll": ["roll"], "pitch": ["pitch"], "yaw": ["yaw"], "tilt": ["roll", "pitch"]}

    def setpoint_change_mask(dfs, sel, max_rate, settle_s):
        """For a derived_attitude_setpoint "<axis>_err_deg" variable: True on samples where that axis's setpoint
        moves faster than max_rate deg/s, or did within the last settle_s seconds. None for other variables."""
        topic, col = sel.split(" -> ", 1)
        axis = col.removesuffix("_err_deg")
        if topic != "derived_attitude_setpoint" or not col.endswith("_err_deg") or axis not in _SP_AXES:
            return None
        sp = dfs.get(topic)
        rate_cols = [f"{a}_sp_rate_dps" for a in _SP_AXES[axis]]
        if sp is None or not set(rate_cols).issubset(sp.columns):
            return None
        moving = (sp[rate_cols].abs() > max_rate).any(axis=1).to_numpy()
        t = sp.index.to_numpy(dtype=float)
        tm = t[moving]
        if not len(tm):
            return pd.Series(False, index=sp.index)
        # Time since the most recent fast-moving sample (inf before the first one)
        last = np.searchsorted(tm, t, side="right") - 1
        since = np.where(last >= 0, t - tm[np.clip(last, 0, None)], np.inf)
        return pd.Series(since <= settle_s, index=sp.index)

    def window_samples(dfs, sel, regions, absolute=False, drop=None):
        """The samples of "topic -> column" inside regions, indexed by time *within the window*: the gaps
        between regions (e.g. time on the ground between two flights) are cut out, so the index runs from 0 to
        the window's total length (in attrs["window_s"]). drop (a boolean Series on the topic's index) leaves
        samples out without shortening the window; attrs["kept_frac"] is the share of in-window samples kept.
        None if the log doesn't have the variable."""
        topic, col = sel.split(" -> ", 1)
        if topic not in dfs or col not in dfs[topic].columns:
            return None
        s = pd.to_numeric(dfs[topic][col], errors="coerce")
        valid = s.notna().to_numpy()
        # Dropped samples become NaN rather than vanishing, so the timeline shows a gap where they were
        dropped = drop.to_numpy(dtype=bool) & valid if drop is not None and len(drop) == len(s) else np.zeros(len(s), bool)
        s = s.mask(dropped)
        if not regions:  # e.g. a log that never took off, compared over "In flight"
            out = pd.Series(dtype=float, index=pd.Index([], dtype=float))
            out.attrs.update(window_s=0.0, kept_frac=np.nan)
            return out
        starts =np.array([r[0] for r in regions], dtype=float)
        ends = np.array([r[1] for r in regions], dtype=float)
        offsets = np.concatenate(([0.0], np.cumsum(ends - starts)[:-1]))
        t = s.index.to_numpy(dtype=float)
        k = np.clip(np.searchsorted(starts, t, side="right") - 1, 0, None)
        inside = ((t >= starts[k]) & (t < ends[k]) if len(starts) else np.zeros(len(t), bool)) & valid
        values = s.to_numpy(dtype=float)[inside]
        out = pd.Series(np.abs(values) if absolute else values, index=(offsets[k] + t - starts[k])[inside])
        out.attrs["window_s"] = float((ends - starts).sum())
        out.attrs["kept_frac"] = float(np.isfinite(values).mean()) if len(values) else np.nan
        return out

    def _metrics(v):
        """COMPARE_METRICS of the samples v (empty if there are none)."""
        if not len(v):
            return {}
        a = np.abs(v)
        return {"RMS": np.sqrt(np.mean(v**2)), "Mean": v.mean(), "Std": v.std(),
                "Median |x|": np.median(a), "95th pct |x|": np.percentile(a, 95), "Max |x|": a.max()}

    def compare_stats(samples):
        """One row per (variable, log) from {variable: {log: window_samples series}}."""
        rows = []
        for var, logs in samples.items():
            for log, s in logs.items():
                v = s.dropna().to_numpy(dtype=float)  # NaN = left out (e.g. during a setpoint change)
                rows.append({"Variable": var, "Log": log, "Window (s)": s.attrs.get("window_s", np.nan), "Samples": len(v),
                             "Kept %": 100 * s.attrs.get("kept_frac", np.nan), **_metrics(v)})
        return pd.DataFrame(rows, columns=["Variable", "Log", "Window (s)", "Samples", "Kept %", *COMPARE_METRICS])

    def compare_group_stats(samples):
        """One row per variable over every log's samples pooled together, so each log counts in proportion to
        its window length (a long flight weighs more than a short one)."""
        rows = []
        for var, logs in samples.items():
            series = [s for s in logs.values() if s.notna().any()]
            v = np.concatenate([s.dropna().to_numpy(dtype=float) for s in series] or [np.array([])])
            in_window = sum(len(s) for s in series)
            rows.append({"Variable": var, "Logs": len(series),
                         "Window (s)": sum(s.attrs.get("window_s", 0.0) for s in series), "Samples": len(v),
                         "Kept %": 100 * len(v) / in_window if in_window else np.nan, **_metrics(v)})
        return pd.DataFrame(rows, columns=["Variable", "Logs", "Window (s)", "Samples", "Kept %", *COMPARE_METRICS])

    def compare_spread(stats, metric):
        """How much metric varies from log to log: one row per variable, every log counting equally."""
        rows = []
        for var, per_log in stats.groupby("Variable", sort=False):
            m = per_log.dropna(subset=[metric])
            if m.empty:
                continue
            lo, hi = m.loc[m[metric].idxmin()], m.loc[m[metric].idxmax()]
            rows.append({"Variable": var, "Logs": len(m), "Mean of logs": m[metric].mean(),
                         "Std between logs": m[metric].std(), "Median of logs": m[metric].median(),
                         "Lowest": lo[metric], "Lowest log": lo["Log"], "Highest": hi[metric], "Highest log": hi["Log"]})
        return pd.DataFrame(rows, columns=["Variable", "Logs", "Mean of logs", "Std between logs", "Median of logs",
                                           "Lowest", "Lowest log", "Highest", "Highest log"])

    def _short(var):
        return var.split(" -> ", 1)[-1]

    # Past this many logs the legend wraps over several rows and crowds the plot: hide it and rely on hover
    # (every trace's hover names its log)
    COMPARE_LEGEND_MAX = 10

    def _legend(logs):
        return dict(showlegend=len(logs) <= COMPARE_LEGEND_MAX, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0))

    def make_compare_bars(stats, metric, logs, group=None):
        """metric for each log, one panel per variable (each with its own Y scale). group (compare_group_stats)
        adds a dashed line per panel at the metric over all logs pooled."""
        variables = list(dict.fromkeys(stats["Variable"]))
        fig = make_subplots(rows=1, cols=max(len(variables), 1), subplot_titles=[_short(v) for v in variables])
        for i, log in enumerate(logs):
            for j, var in enumerate(variables):
                row = stats[(stats["Variable"] == var) & (stats["Log"] == log)]
                if row.empty or pd.isna(row[metric].iloc[0]):
                    continue
                fig.add_trace(go.Bar(
                    x=[_short(var)], y=[row[metric].iloc[0]], name=log, legendgroup=log, showlegend=j == 0,
                    marker_color=compare_color(i), text=[f"{row[metric].iloc[0]:.3g}"], textposition="outside",
                    hovertemplate=f"<b>{log}</b><br>{var}<br>{metric}: %{{y:.4g}}<extra></extra>",
                ), row=1, col=j + 1)
        if group is not None and len(logs) > 1:
            for j, var in enumerate(variables):
                row = group[group["Variable"] == var]
                if not row.empty and pd.notna(row[metric].iloc[0]):
                    fig.add_hline(y=row[metric].iloc[0], line=dict(color=THEME["muted"], width=1.5, dash="dash"),
                                  annotation_text=f"All logs {row[metric].iloc[0]:.3g}", annotation_position="top left",
                                  annotation_font=dict(size=10, color=THEME["muted"]), row=1, col=j + 1)
        fig.update_xaxes(showticklabels=False)
        fig.update_layout(template=THEME["template"], barmode="group", height=round(380 * THEME["height"]),
                          margin=dict(l=60, r=20, t=90, b=30), **_legend(logs), title=dict(text=metric, y=0.98))
        return fig

    def make_compare_distribution(samples, kind, logs):
        """One panel per variable. kind: "Density" (histogram normalised to area 1, so a log's length doesn't
        matter), "Cumulative |x|" (% of the window with |x| below each value) or "Box" (box = middle 50%,
        whiskers = 5th to 95th percentile)."""
        n = max(len(samples), 1)
        fig = make_subplots(rows=n, cols=1, subplot_titles=list(samples), vertical_spacing=min(0.12, 0.5 / n))
        for j, (var, by_log) in enumerate(samples.items()):
            pooled = np.concatenate([s.dropna().to_numpy(dtype=float) for s in by_log.values()] or [np.array([])])
            if not len(pooled):
                continue
            if kind == "Density":
                lo, hi = np.percentile(pooled, [0.5, 99.5])  # ignore the extreme tails so the bulk fills the plot
                edges = np.linspace(lo, hi if hi > lo else lo + 1, 81)
                centers = (edges[:-1] + edges[1:]) / 2
            for i, log in enumerate(logs):
                s = by_log.get(log)
                if s is None or not s.notna().any():
                    continue
                v, color = s.dropna().to_numpy(dtype=float), compare_color(i)
                common = dict(name=log, legendgroup=log, showlegend=j == 0)
                if kind == "Density":
                    density, _ = np.histogram(v, bins=edges, density=True)
                    trace = go.Scatter(x=centers, y=density, mode="lines", line=dict(color=color, width=2, shape="hvh"),
                                       hovertemplate=f"<b>{log}</b><br>%{{x:.3g}}: %{{y:.3g}}<extra></extra>", **common)
                elif kind == "Cumulative |x|":
                    q = np.linspace(0, 1, 401)
                    trace = go.Scatter(x=np.quantile(np.abs(v), q), y=q * 100, mode="lines", line=dict(color=color, width=2),
                                       hovertemplate=f"<b>{log}</b><br>%{{y:.1f}}% of the time |x| ≤ %{{x:.3g}}<extra></extra>",
                                       **common)
                else:
                    p5, q1, med, q3, p95 = np.percentile(v, [5, 25, 50, 75, 95])
                    trace = go.Box(x=[log], q1=[q1], median=[med], q3=[q3], lowerfence=[p5], upperfence=[p95],
                                   marker_color=color, **common)
                fig.add_trace(trace, row=j + 1, col=1)
            if kind == "Box":
                fig.update_xaxes(showticklabels=False, row=j + 1, col=1)
            else:
                fig.update_yaxes(title_text="Density" if kind == "Density" else "% of window", row=j + 1, col=1)
        fig.update_layout(template=THEME["template"], height=round(max(380, 300 * n) * THEME["height"]),
                          margin=dict(l=60, r=20, t=60, b=40), **_legend(logs), hovermode="closest")
        return fig

    def make_compare_timeline(samples, logs, x_mode="pct", smooth_s=0.0, smooth_kind="RMS", max_points=8000):
        """One panel per variable: each log against % of its window (x_mode "pct") or time in the window
        ("time"). smooth_s > 0 replaces the raw value by a centred rolling RMS, mean or median over that many
        seconds (the median ignores short spikes). Left-out (NaN) samples are skipped by the rolling window."""
        n = max(len(samples), 1)
        fig = make_subplots(rows=n, cols=1, shared_xaxes=True, subplot_titles=list(samples),
                            vertical_spacing=min(0.08, 0.4 / n))
        for j, (var, by_log) in enumerate(samples.items()):
            for i, log in enumerate(logs):
                s = by_log.get(log)
                if s is None or len(s) < 2:
                    continue
                window = s.attrs.get("window_s") or s.index.max() or 1.0
                if smooth_s > 0:
                    r = pd.Series(s.to_numpy(dtype=float), index=pd.to_timedelta(s.index, unit="s"))
                    roll = lambda x: x.rolling(f"{smooth_s}s", center=True)
                    if smooth_kind == "RMS":
                        r = np.sqrt(roll(r**2).mean())
                    elif smooth_kind == "Median":
                        r = roll(r).median()
                    else:
                        r = roll(r).mean()
                    # Keep the gaps where samples were left out
                    s = pd.Series(np.where(s.isna(), np.nan, r.to_numpy()), index=s.index)
                s = s.iloc[:: max(1, len(s) // max_points)]
                x = s.index.to_numpy() / window * 100 if x_mode == "pct" else s.index.to_numpy()
                fig.add_trace(go.Scattergl(
                    x=x.astype(np.float32), y=s.to_numpy(dtype=np.float32), mode="lines", name=log, legendgroup=log,
                    showlegend=j == 0, line=dict(color=compare_color(i), width=1.5),
                    hovertemplate=f"<b>{log}</b><br>%{{x:.1f}}: %{{y:.4g}}<extra></extra>",
                ), row=j + 1, col=1)
        fig.update_xaxes(title_text="% of window" if x_mode == "pct" else "Time in window (s)", row=n, col=1)
        fig.update_layout(template=THEME["template"], height=round(max(380, 260 * n) * THEME["height"]),
                          margin=dict(l=60, r=20, t=60, b=40), **_legend(logs), hovermode="closest")
        return fig

    return (
        COMPARE_METRICS,
        COMPARE_WINDOWS,
        compare_group_stats,
        compare_spread,
        compare_stats,
        make_compare_bars,
        make_compare_distribution,
        make_compare_timeline,
        setpoint_change_mask,
        window_regions,
        window_samples,
    )


@app.cell
def _(
    COMPARE_METRICS,
    COMPARE_WINDOWS,
    RADIO_TOPIC,
    dfs,
    load_plot_selection,
    log_options,
    log_picker,
    mo,
    pd,
    re,
):
    _saved = load_plot_selection()

    def _pick(key, options, default):
        """The saved choice if this log still offers it, else default."""
        value = _saved.get(key, default)
        return value if value in options else default

    compare_picker = mo.ui.multiselect(
        options={k: v for k, v in log_options.items() if v != log_picker.value},
        label="Logs to compare with the current one",
        full_width=True,
    )
    _rssi_options = [
        f"{t} -> {c}"
        for t in sorted(dfs) if not t.startswith("derived_")
        for c in dfs[t].columns
        # Radio log link columns: 1RSS/2RSS (RSSI per antenna), RQly (link quality), RSNR, and the T* uplink ones
        if "rssi" in c or c == "link_quality" or (t == RADIO_TOPIC and re.match(r"(\dRSS|RQly|RSNR|TRSS|TQly|TSNR)\(", c))
    ]
    rssi_source = mo.ui.dropdown(options=_rssi_options, value=_rssi_options[0] if _rssi_options else None, label="Signal")
    rssi_bin = mo.ui.slider(5, 200, step=5, value=25, label="Distance bin (m)", show_value=True)
    # Numeric variables only; derived topics (attitude error etc.) first
    _topics = sorted(t for t in dfs if t.startswith("derived_")) + sorted(t for t in dfs if not t.startswith("derived_"))
    _var_options = [f"{t} -> {c}" for t in _topics for c in dfs[t].columns
                    if not c.startswith("timestamp") and pd.api.types.is_numeric_dtype(dfs[t][c])]
    # Choices are saved in the plot selection file (see the save cell below), so they carry over between logs and sessions
    compare_vars = mo.ui.multiselect(
        options=_var_options, value=[v for v in _saved.get("compare_vars", []) if v in _var_options],
        label="Variables to compare", full_width=True,
    )
    compare_window = mo.ui.dropdown(options=COMPARE_WINDOWS, value=_pick("compare_window", COMPARE_WINDOWS, "In flight"),
                                    label="Compare over")
    compare_abs = mo.ui.checkbox(label="Use |value|", value=bool(_saved.get("compare_abs", False)))
    compare_metric = mo.ui.dropdown(options=COMPARE_METRICS, value=_pick("compare_metric", COMPARE_METRICS, "RMS"),
                                    label="Headline metric")
    _dists = ["Cumulative |x|", "Density", "Box"]
    compare_dist = mo.ui.dropdown(options=_dists, value=_pick("compare_dist", _dists, "Cumulative |x|"), label="Distribution")
    _xs = {"% of window": "pct", "Time in window (s)": "time"}
    compare_x = mo.ui.dropdown(options=_xs, value=_pick("compare_x", _xs, "% of window"), label="X axis")
    compare_smooth = mo.ui.slider(0, 10, step=0.5, value=_pick("compare_smooth", [i / 2 for i in range(21)], 2),
                                  label="Smoothing (s)", show_value=True)
    _rolls = ["RMS", "Median", "Mean"]
    compare_smooth_kind = mo.ui.dropdown(options=_rolls, value=_pick("compare_smooth_kind", _rolls, "RMS"), label="Rolling")
    # Attitude error right after a fast setpoint change is mostly expected lag, not poor tracking
    compare_skip_sp = mo.ui.checkbox(label="Ignore setpoint changes", value=bool(_saved.get("compare_skip_sp", False)))
    compare_sp_rate = mo.ui.slider(5, 300, step=5, value=_pick("compare_sp_rate", list(range(5, 301, 5)), 30),
                                   label="Setpoint moving faster than (°/s)", show_value=True)
    compare_settle = mo.ui.slider(0, 2, step=0.05,
                                  value=_pick("compare_settle", [round(i * 0.05, 2) for i in range(41)], 0.3),
                                  label="…and for (s) after", show_value=True)
    return (
        compare_abs,
        compare_dist,
        compare_metric,
        compare_picker,
        compare_settle,
        compare_skip_sp,
        compare_smooth,
        compare_smooth_kind,
        compare_sp_rate,
        compare_vars,
        compare_window,
        compare_x,
        rssi_bin,
        rssi_source,
    )


@app.cell
def _(
    PLOT_SELECTION_FILE,
    compare_abs,
    compare_dist,
    compare_metric,
    compare_settle,
    compare_skip_sp,
    compare_smooth,
    compare_smooth_kind,
    compare_sp_rate,
    compare_vars,
    compare_window,
    compare_x,
    json,
    load_plot_selection,
):
    # Save the Compare logs choices. Saved variables this log doesn't have are kept for the next log.
    _saved = load_plot_selection()
    _new = {
        **_saved,
        "compare_vars": list(compare_vars.value)
        + [v for v in _saved.get("compare_vars", []) if v not in compare_vars.options and v not in compare_vars.value],
        "compare_window": compare_window.selected_key,
        "compare_abs": compare_abs.value,
        "compare_metric": compare_metric.value,
        "compare_dist": compare_dist.value,
        "compare_x": compare_x.selected_key,
        "compare_smooth": compare_smooth.value,
        "compare_smooth_kind": compare_smooth_kind.value,
        "compare_skip_sp": compare_skip_sp.value,
        "compare_sp_rate": compare_sp_rate.value,
        "compare_settle": compare_settle.value,
    }
    if _new != _saved:
        PLOT_SELECTION_FILE.write_text(json.dumps(_new, indent=2))
    return


@app.cell
def _(
    compare_picker,
    dfs,
    get_specs,
    log_dir,
    log_picker,
    mo,
    prepare_log,
    radio_csv_options,
    radio_utc_offset,
    rate_window,
    summarize,
    ulog,
):
    compare_logs = {f"{log_picker.value.relative_to(log_dir)} (current)": dfs}
    compare_summaries = {next(iter(compare_logs)): summarize(dfs, ulog)}
    for _i, _p in enumerate(compare_picker.value):
        with mo.status.spinner(title=f"Loading {_p.name} ({_i + 1}/{len(compare_picker.value)})…"):
            _u, _d = prepare_log(_p, get_specs(), radio_csv_options, radio_utc_offset.value, rate_window.value)
        compare_logs[str(_p.relative_to(log_dir))] = _d
        compare_summaries[str(_p.relative_to(log_dir))] = summarize(_d, _u)
    return compare_logs, compare_summaries


@app.cell
def _(
    compare_abs,
    compare_logs,
    compare_settle,
    compare_skip_sp,
    compare_sp_rate,
    compare_stats,
    compare_vars,
    compare_window,
    setpoint_change_mask,
    window_regions,
    window_samples,
):
    # Each log cut to the comparison window: {variable: {log: samples indexed by time in the window}}
    compare_windows = {log: window_regions(d, compare_window.value) for log, d in compare_logs.items()}
    compare_samples = {}
    compare_missing = []
    compare_unfiltered = set()  # variables the setpoint-change filter doesn't apply to
    for _var in compare_vars.value:
        compare_samples[_var] = {}
        for _log, _d in compare_logs.items():
            _drop = None
            if compare_skip_sp.value:
                _drop = setpoint_change_mask(_d, _var, compare_sp_rate.value, compare_settle.value)
                if _drop is None:
                    compare_unfiltered.add(_var)
            _s = window_samples(_d, _var, compare_windows[_log][0], absolute=compare_abs.value, drop=_drop)
            if _s is None:
                compare_missing.append((_log, _var))
            else:
                compare_samples[_var][_log] = _s
    compare_table = compare_stats(compare_samples)
    return (
        compare_missing,
        compare_samples,
        compare_table,
        compare_unfiltered,
        compare_windows,
    )


@app.cell
def _(
    compare_abs,
    compare_dist,
    compare_group_stats,
    compare_logs,
    compare_metric,
    compare_missing,
    compare_picker,
    compare_samples,
    compare_settle,
    compare_skip_sp,
    compare_smooth,
    compare_smooth_kind,
    compare_sp_rate,
    compare_spread,
    compare_summaries,
    compare_table,
    compare_unfiltered,
    compare_vars,
    compare_window,
    compare_windows,
    compare_x,
    make_compare_bars,
    make_compare_distribution,
    make_compare_timeline,
    mo,
    pd,
    plot_distance_vs_rssi,
    rssi_bin,
    rssi_source,
):
    _logs = list(compare_logs)
    _wanted = {"flight": "in flight", "armed": "armed", "all": "whole log"}[compare_window.value]
    _notes = [f"`{_log}`: no {'land detector' if _wanted == 'in flight' else 'arming state'}, compared over "
              f"**{_used}** instead." for _log, (_, _used) in compare_windows.items() if _used != _wanted]
    _notes += [f"`{_log}` has no `{_var}`." for _log, _var in compare_missing]
    _notes += [f"`{_log}`: nothing {_wanted} to compare." for _log, (_regions, _) in compare_windows.items() if not _regions]
    _notes += [f"`{_var}`: *Ignore setpoint changes* only applies to `derived_attitude_setpoint` error columns, "
               "so it's shown unfiltered." for _var in compare_vars.value if _var in compare_unfiltered]

    if compare_vars.value and len(compare_table):
        def _rounded(df, keep):
            df = df.copy()
            num = [c for c in df.columns if c not in keep]
            df[num] = df[num].astype(float).round(3)
            return df

        _table = _rounded(compare_table, ["Variable", "Log", "Samples"])
        _group = compare_group_stats(compare_samples)
        _group_section = []
        if len(_logs) > 1:
            _group_section = [
                mo.md(f"### All logs together\n*Every log's {_wanted} samples pooled into one set, so a long log "
                      "counts for more than a short one. The dashed line in the chart above is this value.*"),
                mo.ui.table(_rounded(_group, ["Variable", "Logs", "Samples"]), selection=None,
                            show_column_summaries=False, pagination=False),
                mo.md(f"*How much **{compare_metric.value}** varies between logs, each log counting once whatever "
                      "its length:*"),
                mo.ui.table(_rounded(compare_spread(compare_table, compare_metric.value),
                                     ["Variable", "Logs", "Lowest log", "Highest log"]),
                            selection=None, show_column_summaries=False, pagination=False),
                mo.download(data=lambda: _group.to_csv(index=False).encode(), filename="compare_all_logs.csv",
                            mimetype="text/csv", label="Download all-logs summary (CSV)"),
            ]
        _results = [
            mo.md(f"### Headline\n*Per log, over its {_wanted} time only, so logs of different lengths compare fairly. "
                  "RMS is the usual single number for tracking error.*"),
            compare_metric,
            make_compare_bars(compare_table, compare_metric.value, _logs, _group),
            mo.ui.table(_table, selection=None, show_column_summaries=False, page_size=20),
            *_group_section,
            mo.md("### Distribution\n*How often each size of value occurs, independent of how long each log is. "
                  "In **Cumulative |x|** a curve further left (rising sooner) means smaller values.*"),
            compare_dist,
            make_compare_distribution(compare_samples, compare_dist.value, _logs),
            mo.md("### Through the flight\n*Each log stretched to the same width (% of its window), with ground time "
                  "cut out. Rolling RMS smooths the noise so trends and bad patches stand out.*"),
            mo.hstack([compare_x, compare_smooth, compare_smooth_kind], justify="start", gap=2, align="center"),
            make_compare_timeline(compare_samples, _logs, compare_x.value, compare_smooth.value, compare_smooth_kind.value),
        ]
    else:
        _results = [mo.md("*Pick one or more variables to compare.*")]

    _summary = pd.DataFrame(compare_summaries).T.round(1).rename_axis("Log").reset_index()
    _rssi = (
        plot_distance_vs_rssi(compare_logs, *rssi_source.value.split(" -> ", 1), bin_m=rssi_bin.value)
        if rssi_source.value else mo.md("*No RSSI / link-quality columns in this log.*")
    )
    compare_page = mo.vstack([
        compare_picker,
        mo.md("" if compare_picker.value else "*Add logs above to compare them; the current log is always included.*"),
        compare_vars,
        mo.hstack([compare_window, compare_abs, compare_skip_sp]
                  + ([compare_sp_rate, compare_settle] if compare_skip_sp.value else []),
                  justify="start", gap=2, align="center"),
        mo.md("*Leaves out error samples while the setpoint is moving fast and for a settling time after, so the "
              "numbers show how well attitude is held rather than the expected lag behind stick inputs. "
              "**Kept %** in the table shows how much is left.*") if compare_skip_sp.value else mo.md(""),
        mo.callout(mo.md("  \n".join(_notes)), kind="warn") if _notes else mo.md(""),
        *_results,
        mo.accordion({
            "Log summaries": mo.ui.table(_summary, selection=None, show_column_summaries=False),
            "Signal vs distance from home": mo.vstack([mo.hstack([rssi_source, rssi_bin], justify="start", gap=2), _rssi]),
        }),
    ])
    return (compare_page,)


@app.cell
def _(
    Path,
    ULog,
    add_derived_topics,
    datetime,
    json,
    load_dataflash,
    log_start_utc,
    mo,
    summarize,
    timezone,
    topics_of,
):
    # Per-log summaries are cached next to the notebook (keyed by path, size and mtime), so
    # re-opening a folder of 100+ logs only parses the ones that are new or have changed.
    FLEET_CACHE_FILE = mo.notebook_dir() / "drone_fleet_stats_cache.json"
    FLEET_CACHE_VERSION = 2  # bump when summarize() changes so cached rows are recomputed
    # Only the topics summarize() and the derived topics need: parsing just these is far faster than a full load
    FLEET_TOPICS = [
        "vehicle_local_position", "home_position", "vehicle_status", "failsafe_flags", "actuator_armed",
        "battery_status", "vehicle_attitude", "vehicle_gps_position", "telemetry_status",
    ]

    def summarize_file(path):
        """summarize() for one .ulg / .bin plus when it was flown (GPS time, else the file's modification time)."""
        if Path(path).suffix.lower() == ".bin":
            ulog, raw = load_dataflash(path)
        else:
            ulog = ULog(str(path), message_name_filter_list=FLEET_TOPICS)
            raw = topics_of(ulog)
        dfs = add_derived_topics(raw, ulog.initial_parameters)
        row = summarize(dfs, ulog)
        start = log_start_utc(dfs)
        row["Date"] = (start or datetime.fromtimestamp(Path(path).stat().st_mtime, tz=timezone.utc)).isoformat()
        row["Date from GPS"] = start is not None
        return row

    def fleet_cache_key(path):
        p = Path(path).resolve()
        st = p.stat()
        return str(p), {"size": st.st_size, "mtime": st.st_mtime}

    def load_fleet_cache():
        try:
            cache = json.loads(FLEET_CACHE_FILE.read_text())
        except (OSError, ValueError):
            return {}
        return cache["logs"] if cache.get("version") == FLEET_CACHE_VERSION else {}

    def save_fleet_cache(logs):
        FLEET_CACHE_FILE.write_text(json.dumps({"version": FLEET_CACHE_VERSION, "logs": logs}))

    return fleet_cache_key, load_fleet_cache, save_fleet_cache, summarize_file


@app.cell
def _(mo):
    fleet_run = mo.ui.run_button(label="Analyze new logs", kind="success")
    fleet_min_armed = mo.ui.number(start=0, stop=3600, step=5, value=10, label="Ignore logs armed for less than (s)")
    return fleet_min_armed, fleet_run


@app.cell
def _(
    fleet_cache_key,
    fleet_run,
    load_fleet_cache,
    log_dir,
    log_options,
    mo,
    pd,
    save_fleet_cache,
    summarize_file,
):
    _cache = load_fleet_cache()
    _keys = {p: fleet_cache_key(p) for p in log_options.values()}
    _todo = [
        p for p, (k, meta) in _keys.items()
        if k not in _cache or any(_cache[k].get(f) != meta[f] for f in ("size", "mtime"))
    ]
    if fleet_run.value and _todo:
        for _i, _p in enumerate(mo.status.progress_bar(_todo, title="Summarising logs", show_eta=True, show_rate=True)):
            try:
                _row = summarize_file(_p)
            except Exception as e:  # a corrupt or truncated log shouldn't stop the batch
                _row = {"error": f"{type(e).__name__}: {e}"}
            _k, _meta = _keys[_p]
            _cache[_k] = {**_meta, "row": _row}
            if _i % 10 == 9:
                save_fleet_cache(_cache)  # keep progress if the run is interrupted
        save_fleet_cache(_cache)
        _todo = []

    _rows, fleet_errors = [], []
    for _p, (_k, _meta) in _keys.items():
        _entry = _cache.get(_k)
        if _entry is None or _p in _todo:
            continue
        _name = str(_p.relative_to(log_dir))
        if "error" in _entry["row"]:
            fleet_errors.append((_name, _entry["row"]["error"]))
        else:
            _rows.append({"Log": _name, **_entry["row"]})
    fleet_all = pd.DataFrame(_rows)
    if not fleet_all.empty:
        fleet_all["Date"] = pd.to_datetime(fleet_all["Date"], utc=True)
        fleet_all = fleet_all.sort_values("Date").reset_index(drop=True)
    fleet_pending = len(_todo)
    return fleet_all, fleet_errors, fleet_pending


@app.cell
def _(fleet_all, mo):
    _metrics = [c for c in fleet_all.columns if c not in ("Log", "Date", "Date from GPS")]
    fleet_metric = mo.ui.dropdown(
        options=_metrics,
        value="Max horizontal distance (m)" if "Max horizontal distance (m)" in _metrics else (_metrics[0] if _metrics else None),
        label="Statistic",
    )
    fleet_x = mo.ui.dropdown(options=["Flight #", "Date"] + _metrics, value="Flight #", label="Plot against")
    return fleet_metric, fleet_x


@app.cell
def _(
    fleet_all,
    fleet_errors,
    fleet_metric,
    fleet_min_armed,
    fleet_pending,
    fleet_run,
    fleet_x,
    log_dir,
    make_fleet_histogram,
    make_fleet_trend_figure,
    mo,
    pd,
):
    _status = mo.md(
        f"{len(fleet_all)} logs analysed in `{log_dir}`"
        + (f" · **{fleet_pending} not analysed yet**" if fleet_pending else "")
        + (f" · {len(fleet_errors)} could not be read" if fleet_errors else "")
    )
    _controls = mo.hstack([fleet_run, fleet_min_armed, _status], justify="start", gap=2, align="center")

    if fleet_all.empty or fleet_metric.value is None:
        fleet_page = mo.vstack([
            _controls,
            mo.callout(mo.md("Click **Analyze new logs** to summarise every log in the log directory. "
                             "Results are cached in `drone_fleet_stats_cache.json`, so later runs only parse new logs."),
                       kind="info"),
        ])
    else:
        # Logs that were never really flown (bench tests, quick arm/disarms) would swamp the statistics
        _armed = fleet_all.get("Armed time (s)", pd.Series(0.0, index=fleet_all.index)).fillna(0)
        _fleet = fleet_all[_armed >= fleet_min_armed.value].reset_index(drop=True)
        _fleet.insert(0, "Flight #", range(1, len(_fleet) + 1))
        _metric = fleet_metric.value
        _v = _fleet[_metric].dropna()
        _armed_h = _fleet.get("Armed time (s)", pd.Series(dtype=float)).sum() / 3600

        if _v.empty:
            _cards = mo.callout(f"No logs have a value for {_metric}.", kind="warn")
        else:
            _best = _fleet.loc[_fleet[_metric].idxmax()]
            _cards = mo.hstack([
                mo.stat(value=f"{len(_fleet)}", label="Flights", caption=f"{len(fleet_all) - len(_fleet)} filtered out", bordered=True),
                mo.stat(value=f"{_armed_h:,.1f} h", label="Total armed time", bordered=True),
                mo.stat(value=f"{_v.median():,.1f}", label=f"Median · {_metric}", bordered=True),
                mo.stat(value=f"{_v.mean():,.1f}", label="Mean", caption=f"σ {_v.std():,.1f}", bordered=True),
                mo.stat(value=f"{_v.quantile(0.9):,.1f}", label="90th percentile", bordered=True),
                mo.stat(value=f"{_v.max():,.1f}", label="Max", caption=_best["Log"], bordered=True),
            ], wrap=True, justify="start", gap=0.5)

        _table = _fleet.assign(Date=_fleet["Date"].dt.strftime("%Y-%m-%d %H:%M")).round(1)
        fleet_page = mo.vstack([
            _controls,
            mo.hstack([fleet_metric, fleet_x], justify="start", gap=2),
            _cards,
            mo.hstack([
                make_fleet_trend_figure(_fleet, _metric, fleet_x.value),
                make_fleet_histogram(_fleet, _metric),
            ], widths=[3, 2], align="start"),
            mo.md("### All flights"),
            mo.ui.table(_table, selection=None, page_size=25),
            mo.accordion({f"Unreadable logs ({len(fleet_errors)})": mo.ui.table(
                pd.DataFrame(fleet_errors, columns=["Log", "Error"]), selection=None)}) if fleet_errors else mo.md(""),
        ])
    return (fleet_page,)


@app.cell
def _(dfs, mo):
    data_topic = mo.ui.dropdown(
        options=sorted(dfs),
        value="vehicle_local_position" if "vehicle_local_position" in dfs else sorted(dfs)[0],
        label="Topic",
        searchable=True,
    )
    return (data_topic,)


@app.cell
def _(data_topic, dfs, log_picker, mo, np):
    _df = dfs[data_topic.value]
    with np.errstate(invalid="ignore"):  # inf/NaN columns are common in PX4 topics
        _describe = _df.describe().T
    data_page = mo.vstack([
        mo.hstack([
            data_topic,
            mo.md(f"{len(_df):,} rows · {len(_df.columns)} columns"),
            mo.download(data=lambda: _df.to_csv().encode(), filename=f"{log_picker.value.stem}_{data_topic.value}.csv",
                        mimetype="text/csv", label="Download CSV"),
        ], justify="start", gap=2, align="center"),
        mo.ui.table(_df.reset_index(), selection=None, page_size=20),
        mo.accordion({"Summary statistics": _describe}),
    ])
    return (data_page,)


@app.cell
def _(mo, pd, ulog):
    _params = pd.DataFrame(sorted(ulog.initial_parameters.items()), columns=["Parameter", "Value"])
    _changed = pd.DataFrame(
        [((ts - ulog.start_timestamp) / 1e6, name, value) for ts, name, value in ulog.changed_parameters],
        columns=["Time (s)", "Parameter", "Value"],
    ).round({"Time (s)": 2})
    params_page = mo.vstack([
        mo.md(f"### Parameters at boot ({len(_params)})"),
        mo.ui.table(_params, selection=None, page_size=25),
        mo.md(f"### Changed during the log ({len(_changed)})"),
        mo.ui.table(_changed, selection=None, page_size=15) if len(_changed) else mo.md("*None.*"),
    ])
    return (params_page,)


@app.cell
def _(PALETTE, THEME, go, make_subplots, nearest_align, np, pd):
    BIN_AGGS = {"Mean": "mean", "Median": "median", "Min": "min", "Max": "max", "Std dev": "std", "Samples": "count"}
    # The line overlay can show many logs at once: tab10, then its lighter tab20 partners
    LINE_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
                   "#bcbd22", "#17becf", "#aec7e8", "#ffbb78", "#98df8a", "#ff9896", "#c5b0d5", "#c49c94",
                   "#f7b6d2", "#c7c7c7", "#dbdb8d", "#9edae5"]

    # Legend in its own strip under the X axis title, centred, wrapping into rows: the plots keep the full
    # width and it reads like a matplotlib fig.legend(loc="lower center"). "container" places it relative to the
    # whole figure, so it never overlaps the axis title however tall the figure is.
    BOTTOM_LEGEND = dict(orientation="h", x=0.5, xanchor="center", y=0, yref="container", yanchor="bottom")

    def threshold_by_bin(samples, threshold, min_samples=1):
        """Per bin of one log's binned_samples: how many values are above threshold, out of how many, and the %."""
        g = (samples.assign(above=samples["value"] > threshold).groupby("bin")["above"]
             .agg(Above="sum", Samples="count").reset_index())
        g = g[g["Samples"] >= min_samples].copy()
        g["% above"] = 100 * g["Above"] / g["Samples"]
        return g

    def threshold_table(samples_by_log, threshold, min_samples=1):
        """threshold_by_bin for every log, as one table with a Log column."""
        cols = ["Log", "Bin centre", "% above", "Above", "Samples"]
        tables = [threshold_by_bin(s, threshold, min_samples).rename(columns={"bin": "Bin centre"}).assign(Log=label)
                  for label, s in samples_by_log.items()]
        tables = [t for t in tables if not t.empty]
        return pd.concat(tables, ignore_index=True)[cols] if tables else pd.DataFrame(columns=cols)

    def make_binned_lines_figure(samples_by_var, bin_sel, std_panel=True, min_samples=1, mean_vars=None, threshold=None):
        """Mean of each value per bin, one line per log, shaded +/-1 std; stacked panels sharing the bin axis.

        samples_by_var is {value_sel: {log label: binned_samples(...)}}. mean_vars (default: every value) get a
        mean +/-std panel each; with std_panel the first also gets a panel of its std-dev per bin (high = bursty).
        threshold=(value_sel, level) adds a bottom panel of the % of that value's samples above level, the
        "% above threshold" chart on the same bins. Bins with fewer than min_samples samples are left out.
        Clicking a log in the legend hides it everywhere."""
        value_sels = list(mean_vars or samples_by_var)
        panels = [("mean", value_sels[0])] + ([("std", value_sels[0])] if std_panel else []) \
            + [("mean", v) for v in value_sels[1:]] + ([("threshold", threshold[0])] if threshold else [])

        def title(kind, v):
            col = v.split(" -> ", 1)[1]
            if kind == "mean":
                return f"{col} vs {bin_sel.split(' -> ', 1)[1]} (shaded = ±1 std)"
            if kind == "std":
                return f"{col} variance"
            return f"% of samples with {col} > {threshold[1]:g}%"

        titles = [title(kind, v) for kind, v in panels]
        # Fixed pixel gap between panels for each one's X tick labels and the next panel's title
        fig_height = round((330 * len(panels) + 60) * THEME["height"])
        spacing = min(70 * THEME["height"] / max(fig_height - 100, 1), 0.9 / max(len(panels) - 1, 1))
        fig = make_subplots(rows=len(panels), cols=1, shared_xaxes=True, vertical_spacing=spacing, subplot_titles=titles)
        symbols = ["circle", "square", "triangle-up", "diamond", "x", "star"]
        labels = list(dict.fromkeys(label for logs in samples_by_var.values() for label in logs))
        for row, (kind, value_sel) in enumerate(panels, start=1):
            symbol = symbols[(row - 1) % len(symbols)]
            for i, label in enumerate(labels):
                samples = samples_by_var[value_sel].get(label)
                if samples is None or samples.empty:
                    continue
                color = LINE_COLORS[i % len(LINE_COLORS)]
                if kind == "threshold":
                    g = threshold_by_bin(samples, threshold[1], min_samples)
                    if g.empty:
                        continue
                    fig.add_trace(go.Scatter(
                        x=g["bin"], y=g["% above"], mode="lines+markers", name=label, legendgroup=label,
                        showlegend=row == 1, line=dict(color=color, width=2),
                        marker=dict(symbol=symbol, size=7, color=color, line=dict(color=THEME["outline"], width=0.5)),
                        customdata=g[["Above", "Samples"]].to_numpy(),
                        hovertemplate=(f"<b>{label}</b><br>%{{x:.4g}}<br>{value_sel.split(' -> ', 1)[1]} > {threshold[1]:g}%: "
                                       "%{y:.1f}% of samples<br>%{customdata[0]:,} of %{customdata[1]:,} samples<extra></extra>"),
                    ), row=row, col=1)
                    continue
                s = samples.groupby("bin")["value"].agg(["mean", "std", "count"])
                s = s[s["count"] >= min_samples].reset_index()
                if s.empty:
                    continue
                group = dict(legendgroup=label, showlegend=False)
                if kind == "mean":
                    lo, hi = s["mean"] - s["std"].fillna(0), s["mean"] + s["std"].fillna(0)
                    fig.add_trace(go.Scatter(x=s["bin"], y=hi, mode="lines", line=dict(width=0), hoverinfo="skip", **group),
                                  row=row, col=1)
                    fig.add_trace(go.Scatter(x=s["bin"], y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                                             fillcolor=_rgba(color, 0.15), hoverinfo="skip", **group), row=row, col=1)
                    y, dash = s["mean"], "solid"
                else:
                    y, dash = s["std"], "dash"
                fig.add_trace(go.Scatter(
                    x=s["bin"], y=y, mode="lines+markers", name=label, legendgroup=label, showlegend=row == 1,
                    line=dict(color=color, width=2, dash=dash),
                    marker=dict(symbol=symbol, size=7, color=color, line=dict(color=THEME["outline"], width=0.5)),
                    customdata=s[["std", "count"]].to_numpy(),
                    hovertemplate=(f"<b>{label}</b><br>%{{x:.4g}}<br>{'Mean' if kind == 'mean' else 'Std dev'}: %{{y:.3g}}"
                                   + ("<br>Std: %{customdata[0]:.3g}" if kind == "mean" else "")
                                   + "<br>Samples: %{customdata[1]}<extra></extra>"),
                ), row=row, col=1)
            if kind == "threshold":
                fig.update_yaxes(title_text=f"% {value_sel.split(' -> ', 1)[1]} > {threshold[1]:g}%",
                                 range=[-2, 102], row=row, col=1)
            else:
                fig.update_yaxes(title_text=f"{value_sel.split(' -> ', 1)[1]}" + (" std-dev in bin" if kind == "std" else ""),
                                 row=row, col=1)
        # Subplot titles sit left-aligned above each panel, matplotlib's ax.set_title(loc="left") look
        for ann in fig.layout.annotations:
            ann.update(x=0, xanchor="left", font=dict(size=13, color=THEME["fg"]))
        fig.update_xaxes(title_text=bin_sel.split(" -> ", 1)[1], row=len(panels), col=1)
        fig.update_xaxes(showticklabels=True)  # tick labels on every panel, not just the bottom one
        fig.update_layout(
            template=THEME["template"], height=fig_height, hovermode="closest",
            margin=dict(l=70, r=20, t=50, b=50),
            legend=dict(BOTTOM_LEGEND, groupclick="togglegroup"),
        )
        return fig

    def make_threshold_figure(samples_by_log, bin_sel, value_sel, threshold, min_samples=1):
        """Per bin, the % of value_sel samples above threshold (e.g. link quality > 90 by signal strength),
        one line per log. Returns (figure, per-bin table). Bins with fewer than min_samples are left out."""
        col, bin_col = value_sel.split(" -> ", 1)[1], bin_sel.split(" -> ", 1)[1]
        fig = go.Figure()
        for i, (label, samples) in enumerate(samples_by_log.items()):
            g = threshold_by_bin(samples, threshold, min_samples)
            if g.empty:
                continue
            color = LINE_COLORS[i % len(LINE_COLORS)]
            fig.add_trace(go.Scatter(
                x=g["bin"], y=g["% above"], mode="lines+markers", name=label,
                line=dict(color=color, width=2),
                marker=dict(size=7, color=color, line=dict(color=THEME["outline"], width=0.5)),
                customdata=g[["Above", "Samples"]].to_numpy(),
                hovertemplate=(f"<b>{label}</b><br>{bin_col}: %{{x:.4g}}<br>{col} > {threshold:g}%: %{{y:.1f}}% of samples"
                               "<br>%{customdata[0]:,} of %{customdata[1]:,} samples<extra></extra>"),
            ))
        fig.update_layout(
            title=f"% of samples with {col} > {threshold:g}% by {bin_col}",
            template=THEME["template"], height=round(480 * THEME["height"]), hovermode="closest",
            margin=dict(l=70, r=20, t=50, b=50), xaxis_title=bin_col, yaxis_title=f"% of samples with {col} > {threshold:g}%",
            yaxis=dict(range=[-2, 102]),
            legend=BOTTOM_LEGEND,
        )
        return fig, threshold_table(samples_by_log, threshold, min_samples)

    def nice_bin_width(values, target_bins=30):
        """A 1/2/5 x 10^n width giving about target_bins bins; at least 1 for whole-number data (dBm, %)."""
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        if len(v) < 2 or v.max() == v.min():
            return 1.0
        raw = (v.max() - v.min()) / target_bins
        mag = 10 ** np.floor(np.log10(raw))
        width = next(m * mag for m in (1, 2, 5, 10) if m * mag >= raw)
        if np.allclose(v, np.round(v)):
            width = max(1.0, float(np.round(width)))
        return float(width)

    def binned_samples(dfs, bin_sel, value_sel, width):
        """DataFrame(bin, value): every value_sel sample with the centre of the bin_sel bin it falls in.

        Bins are centred on multiples of width (e.g. -80 dBm covers -81 to -79 at width 2). The value is
        taken from the same row when both come from one topic, otherwise from its nearest sample in time.
        """
        bt, bc = bin_sel.split(" -> ", 1)
        vt, vc = value_sel.split(" -> ", 1)
        b = dfs[bt][bc].astype(float)
        v = dfs[vt][vc].astype(float).to_numpy() if vt == bt else nearest_align(dfs[vt][vc].astype(float), b.index).to_numpy()
        ok = np.isfinite(b.to_numpy()) & np.isfinite(v)
        return pd.DataFrame({"bin": np.round(b.to_numpy()[ok] / width) * width, "value": v[ok]})

    def binned_stats(samples_by_log, width):
        """One row per log and bin: the bin's range and every BIN_AGGS statistic of the values in it."""
        rows = []
        for label, samples in samples_by_log.items():
            grouped = samples.groupby("bin")["value"]
            out = grouped.agg(list(BIN_AGGS.values())).rename(columns={v: k for k, v in BIN_AGGS.items()})
            out.insert(0, "To", out.index + width / 2)
            out.insert(0, "From", out.index - width / 2)
            out["% of samples"] = 100 * out["Samples"] / max(len(samples), 1)  # of this log's samples
            rows.append(out.rename_axis("Bin centre").reset_index().assign(Log=label))
        stats = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["Log", "Bin centre"])
        return stats[["Log"] + [c for c in stats.columns if c != "Log"]]

    def _rgba(hex_color, alpha):
        return "rgba({}, {}, {}, {})".format(*(int(hex_color[k:k + 2], 16) for k in (1, 3, 5)), alpha)

    def _binned_layout(fig, title, bin_sel, value_sel, n_logs):
        fig.update_layout(
            title=title, template=THEME["template"], height=round(520 * THEME["height"]), showlegend=n_logs > 1,
            legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
            margin=dict(l=60, r=20, t=70 if n_logs > 1 else 50, b=40), xaxis_title=bin_sel, yaxis_title=value_sel,
        )
        return fig

    def make_violin_figure(samples_by_log, bin_sel, value_sel, width, by_count=False, max_per_bin=5000):
        """One violin per bin (and per log): its width at each height is the density of values there.
        Two logs share each violin, one per side; more sit side by side. by_count also scales each violin by
        how many samples its bin holds."""
        logs = {k: v for k, v in samples_by_log.items() if not v.empty}
        # Plotly's automatic smoothing collapses to thin spikes when many values repeat (e.g. link quality
        # sitting at 100), so smooth by a fixed share of the value range instead
        values = pd.concat([v["value"] for v in logs.values()]) if logs else pd.Series(dtype=float)
        span = values.max() - values.min() if len(values) else 0
        bandwidth = span / 40 if span > 0 else None
        split = len(logs) == 2
        fig = go.Figure()
        for i, (label, samples) in enumerate(logs.items()):
            # Thin very full bins so the browser's density estimate stays quick
            groups = samples.groupby("bin")["value"]
            stride = (groups.transform("size") // max_per_bin).clip(lower=1)
            thinned = samples[groups.cumcount() % stride == 0]
            color = PALETTE[i % len(PALETTE)]
            fig.add_trace(go.Violin(
                x=thinned["bin"], y=thinned["value"], name=label, legendgroup=label, scalegroup="all",
                # Grouped violins share the bin's slot, so Plotly sizes them; otherwise fill the bin
                width=None if len(logs) > 2 else width * 0.92,
                side=("negative" if i == 0 else "positive") if split else "both",
                scalemode="count" if by_count else "width", spanmode="hard", bandwidth=bandwidth,
                line=dict(color=color, width=1.5), fillcolor=_rgba(color, 0.45),
                box=dict(visible=True, width=0.25, fillcolor=THEME["box_fill"], line=dict(color=THEME["muted"], width=1)),
                meanline=dict(visible=True, color=THEME["fg"], width=1), points=False,
                hoveron="violins+kde",
            ))
        fig.update_layout(violinmode="group" if len(logs) > 2 else "overlay", violingap=0.1, violingroupgap=0.05)
        return _binned_layout(fig, f"{value_sel} by {bin_sel} ({width:g} per bin)", bin_sel, value_sel, len(logs))

    def make_binned_figure(stats, bin_sel, value_sel, width, agg="Mean"):
        """One bar per bin, grouped side by side when there are several logs."""
        logs = list(dict.fromkeys(stats["Log"]))
        fig = go.Figure()
        for i, label in enumerate(logs):
            rows = stats[stats["Log"] == label]
            fig.add_trace(go.Bar(
                x=rows["Bin centre"], y=rows[agg], name=label, width=width * 0.92 / len(logs),
                marker=dict(color=PALETTE[i % len(PALETTE)]),
                customdata=rows[["From", "To", "Samples"]].to_numpy(),
                hovertemplate=(f"{label}<br>{bin_sel.split(' -> ', 1)[1]}: %{{customdata[0]:.4g}} to %{{customdata[1]:.4g}}<br>"
                               f"{agg}: %{{y:.4g}}<br>%{{customdata[2]}} samples<extra></extra>"),
            ))
        fig.update_layout(barmode="group", bargap=0.08, bargroupgap=0)
        return _binned_layout(fig, f"{agg} of {value_sel} by {bin_sel} ({width:g} per bin)", bin_sel,
                              f"{agg} of {value_sel}", len(logs))

    return (
        BIN_AGGS,
        LINE_COLORS,
        binned_samples,
        binned_stats,
        make_binned_figure,
        make_binned_lines_figure,
        make_threshold_figure,
        make_violin_figure,
        nice_bin_width,
        threshold_table,
    )


@app.cell
def _(BIN_AGGS, dfs, load_plot_selection, log_options, log_picker, mo):
    # Variables for the binned histogram, derived (and custom) topics listed first
    _topics = sorted(t for t in dfs if t.startswith("derived_")) + sorted(t for t in dfs if not t.startswith("derived_"))
    hist_options = [f"{t} -> {c}" for t in _topics for c in dfs[t].columns if not c.startswith("timestamp")]
    _saved = load_plot_selection()

    def _pick(key, default):
        v = _saved.get(key, default)
        return v if v in hist_options else (default if default in hist_options else None)

    hist_bin_var = mo.ui.dropdown(options=hist_options, value=_pick("hist_bin", "derived_custom_radio_status -> Dbs"),
                                  label="Bin by", searchable=True)
    hist_value_var = mo.ui.dropdown(options=hist_options, value=_pick("hist_value", "derived_custom_radio_status -> Link_quality"),
                                    label="Value", searchable=True)
    hist_agg = mo.ui.dropdown(options=list(BIN_AGGS), value=_saved.get("hist_agg") if _saved.get("hist_agg") in BIN_AGGS else "Mean",
                              label="Bar height")
    _charts = ["Violin", "Bars", "Lines (mean ± std)", "% above threshold"]
    hist_chart = mo.ui.dropdown(options=_charts, value=_saved.get("hist_chart") if _saved.get("hist_chart") in _charts else "Violin",
                                label="Chart")
    hist_by_count = mo.ui.checkbox(label="Wider violins for bins with more samples", value=bool(_saved.get("hist_by_count", False)))
    # Line chart only: extra values, each in its own panel below, plus a std-dev panel for the main value
    hist_extra_vars = mo.ui.multiselect(options=hist_options, value=[v for v in _saved.get("hist_extra", []) if v in hist_options],
                                        label="Extra panels")
    hist_std_panel = mo.ui.checkbox(label="Std-dev panel", value=bool(_saved.get("hist_std_panel", True)))
    hist_min_samples = mo.ui.number(start=1, stop=10_000, step=1, value=int(_saved.get("hist_min_samples", 1)),
                                    label="Min samples per bin")
    # "% above threshold" chart: share of samples in each bin whose value is above this (e.g. link quality > 90)
    hist_threshold = mo.ui.number(start=-1e6, stop=1e6, step=1, value=float(_saved.get("hist_threshold", 90)),
                                  label="Threshold (value >)")
    # Line chart only: add the "% above threshold" chart as a bottom panel, for this variable
    hist_thresh_var = mo.ui.dropdown(options=hist_options, value=_pick("hist_thresh_var", None),
                                     label="Threshold panel", searchable=True, allow_select_none=True)
    # High values on the left, e.g. so negative dBm runs from strong signal (left) to weak (right)
    hist_flip_x = mo.ui.checkbox(label="Flip X axis", value=bool(_saved.get("hist_flip_x", False)))
    hist_logs = mo.ui.multiselect(
        options={k: v for k, v in log_options.items() if v != log_picker.value},
        label="Logs to compare with the current one",
        full_width=True,
    )
    hist_pool = mo.ui.checkbox(label="Pool all logs into one", value=False)
    return (
        hist_agg,
        hist_bin_var,
        hist_by_count,
        hist_chart,
        hist_extra_vars,
        hist_flip_x,
        hist_logs,
        hist_min_samples,
        hist_pool,
        hist_std_panel,
        hist_thresh_var,
        hist_threshold,
        hist_value_var,
    )


@app.cell
def _(
    dfs,
    get_specs,
    hist_logs,
    log_dir,
    log_picker,
    mo,
    prepare_log,
    radio_csv_options,
    radio_utc_offset,
    rate_window,
):
    # Topic dicts for the binned plot: the current log plus any picked ones, each prepared like the current one.
    # Short labels for legends and tables: just the file name when every log is in one folder, otherwise the
    # path from the log folder; never the file extension.
    _same_folder = len({p.parent for p in [log_picker.value, *hist_logs.value]}) == 1

    def _short(p):
        return p.stem if _same_folder else str(p.relative_to(log_dir).with_suffix(""))

    hist_log_dfs = {f"{_short(log_picker.value)} (current)": dfs}
    for _i, _p in enumerate(hist_logs.value):
        with mo.status.spinner(title=f"Loading {_p.name} ({_i + 1}/{len(hist_logs.value)})…"):
            hist_log_dfs[_short(_p)] = prepare_log(
                _p, get_specs(), radio_csv_options, radio_utc_offset.value, rate_window.value)[1]
    return (hist_log_dfs,)


@app.cell
def _(dfs, hist_bin_var, mo, nice_bin_width):
    # Bin width starts at a sensible value for the chosen variable and resets when it changes
    _v = dfs[hist_bin_var.value.split(" -> ")[0]][hist_bin_var.value.split(" -> ", 1)[1]] if hist_bin_var.value else []
    _w = nice_bin_width(_v)
    hist_width = mo.ui.number(start=_w / 100, stop=_w * 1000, step=_w / 10 if _w < 1 else 0.5, value=_w, label="Bin width")
    return (hist_width,)


@app.cell
def _(
    LINE_COLORS,
    PALETTE,
    binned_samples,
    binned_stats,
    hist_agg,
    hist_bin_var,
    hist_by_count,
    hist_chart,
    hist_extra_vars,
    hist_flip_x,
    hist_log_dfs,
    hist_logs,
    hist_min_samples,
    hist_pool,
    hist_std_panel,
    hist_thresh_var,
    hist_threshold,
    hist_value_var,
    hist_width,
    make_binned_figure,
    make_binned_lines_figure,
    make_threshold_figure,
    make_violin_figure,
    mo,
    pd,
    threshold_table,
):
    _violin = hist_chart.value == "Violin"
    _lines = hist_chart.value.startswith("Lines")
    _threshold = hist_chart.value.startswith("%")

    def _flip(fig):
        """High values on the left when Flip X axis is ticked (all panels of a stacked chart)."""
        return fig.update_xaxes(autorange="reversed") if hist_flip_x.value else fig

    # The line chart can also carry the "% above threshold" chart as its bottom panel
    _thresh_var = hist_thresh_var.value if _lines else hist_value_var.value if _threshold else None
    _options = ([hist_std_panel, hist_min_samples] if _lines else [hist_threshold, hist_min_samples] if _threshold
                else [hist_by_count] if _violin else [hist_agg])
    _controls = mo.vstack([
        mo.hstack([hist_bin_var, hist_value_var, hist_width, hist_flip_x, hist_chart, *_options]
                  + ([hist_pool] if hist_logs.value else []),
                  justify="start", gap=2, align="end"),
        *([mo.hstack([hist_extra_vars, hist_thresh_var] + ([hist_threshold] if hist_thresh_var.value else []),
                     justify="start", gap=2, align="end")] if _lines else []),
    ])

    def _ranking(stats):
        """Which link held up best, from a threshold_table: summary table (best first) plus the per-bin table."""
        # The overall % is skewed by how long each flight spent at each signal level, so also average the
        # per-bin % over only the bins every log reached (a like-for-like comparison)
        shared = stats.groupby("Bin centre")["Log"].transform("nunique") == stats["Log"].nunique()
        summary = stats.groupby("Log", sort=False).agg(Samples=("Samples", "sum"), Above=("Above", "sum")).reset_index()
        summary["Overall % above"] = 100 * summary["Above"] / summary["Samples"]
        # How far down the bin axis each link kept at least half its samples above the threshold
        # (for signal strength: the weakest signal it still mostly worked at; lower is better)
        held = stats[stats["% above"] >= 50].groupby("Log")["Bin centre"].min().rename("Lowest bin ≥ 50% above")
        summary = (summary
                   .merge(stats[shared].groupby("Log")["% above"].mean().rename("Mean % above (shared bins)")
                          .reset_index(), on="Log", how="left")
                   .merge(held.reset_index(), on="Log", how="left"))
        # Averages within 1% count as a tie, broken by how far down each link held up
        summary = (summary.assign(_key=summary["Mean % above (shared bins)"].round(0))
                   .sort_values(["_key", "Lowest bin ≥ 50% above"], ascending=[False, True]).drop(columns="_key"))
        return [
            mo.md(f"**Which link held up best** ({_thresh_var.split(' -> ', 1)[1]} > {hist_threshold.value:g}%): "
                  f"ranked by the average of each bin's % over the {int(stats.loc[shared, 'Bin centre'].nunique())} "
                  "bins every log has samples in."),
            mo.ui.table(summary.drop(columns="Above").round(2), selection=None, show_column_summaries=False),
            mo.ui.table((stats if stats["Log"].nunique() > 1 else stats.drop(columns="Log")).round(2),
                        selection=None, show_column_summaries=False, page_size=15),
        ]

    # Lines can overlay as many logs as there are distinct colours; violins and bars get crowded sooner
    _max_logs = len(LINE_COLORS) if (_lines or _threshold) else len(PALETTE)
    _notes = []
    if not (hist_bin_var.value and hist_value_var.value):
        _body = mo.md("*Pick a variable to bin by and a value to show for each bin.*")
    else:
        _mean_vars = [hist_value_var.value] + ([v for v in hist_extra_vars.value if v != hist_value_var.value] if _lines else [])
        _values = list(dict.fromkeys(_mean_vars + ([_thresh_var] if _thresh_var else [])))
        # {value: {log: samples}}; a log missing any of the variables is left out of every panel
        _by_var, _missing = {v: {} for v in _values}, []
        for _label, _d in hist_log_dfs.items():
            try:
                _got = {v: binned_samples(_d, hist_bin_var.value, v, hist_width.value) for v in _values}
            except KeyError:  # this log doesn't have one of the variables (e.g. no radio_status)
                _missing.append(_label)
                continue
            for _v, _s in _got.items():
                if not _s.empty:
                    _by_var[_v][_label] = _s
        if _missing:
            _notes.append(f"Not in {len(_missing)} log(s), so left out: " + ", ".join(f"`{m}`" for m in _missing))
        _n_logs = len(set().union(*(set(d) for d in _by_var.values())))
        if _n_logs > 1 and (hist_pool.value or _n_logs > _max_logs):
            if not hist_pool.value:
                _notes.append(f"More than {_max_logs} logs, so they're pooled into one.")
            _by_var = {v: ({f"All {_n_logs} logs": pd.concat(d.values(), ignore_index=True)} if d else {})
                       for v, d in _by_var.items()}
        _samples = _by_var[hist_value_var.value]
        if not _samples:
            _body = mo.md("*No samples where both variables have a value.*")
        elif _threshold:
            _fig, _stats = make_threshold_figure(_samples, hist_bin_var.value, hist_value_var.value,
                                                 hist_threshold.value, hist_min_samples.value)
            _body = mo.vstack([_flip(_fig), *_ranking(_stats)])
        elif _lines:
            _fig = make_binned_lines_figure(
                _by_var, hist_bin_var.value, hist_std_panel.value, hist_min_samples.value, mean_vars=_mean_vars,
                threshold=(_thresh_var, hist_threshold.value) if _thresh_var else None)
            # One table for the mean panels, with a column saying which value each row is for
            _stats = pd.concat([binned_stats(_by_var[v], hist_width.value).assign(Value=v) for v in _mean_vars if _by_var[v]],
                               ignore_index=True)
            _stats = _stats[_stats["Samples"] >= hist_min_samples.value]
            if len(_mean_vars) == 1:
                _stats = _stats.drop(columns="Value")
            _t_stats = (threshold_table(_by_var[_thresh_var], hist_threshold.value, hist_min_samples.value)
                        if _thresh_var else None)
            _body = mo.vstack([
                _flip(_fig),
                mo.ui.table((_stats if _n_logs > 1 else _stats.drop(columns="Log")).round(3),
                            selection=None, show_column_summaries=False, page_size=15),
                *(_ranking(_t_stats) if _t_stats is not None and not _t_stats.empty else []),
            ])
        else:
            _stats = binned_stats(_samples, hist_width.value)
            _fig = (make_violin_figure(_samples, hist_bin_var.value, hist_value_var.value, hist_width.value, hist_by_count.value)
                    if _violin else make_binned_figure(_stats, hist_bin_var.value, hist_value_var.value, hist_width.value, hist_agg.value))
            _body = mo.vstack([
                _flip(_fig),
                mo.ui.table((_stats if _n_logs > 1 else _stats.drop(columns="Log")).round(3),
                            selection=None, show_column_summaries=False, page_size=15),
            ])
    histogram_page = mo.vstack([
        mo.md("Each sample of **Value** goes into the bin of **Bin by** at the same moment. "
              + ("Each line is one log's mean per bin, shaded ±1 standard deviation. The std-dev panel shows how "
                 "much the value jumps around within each bin, and **Extra panels** add more values on the same bins. "
                 "Click a log in the legend to hide it in every panel."
                 if _lines else
                 "Each point is the % of samples in that bin whose **Value** is above **Threshold**, one line per log: "
                 "e.g. bin by signal strength with link quality as the value to see down to what signal each link "
                 "kept its quality up. The higher a log's line stays at weak signal, the better that link held up."
                 if _threshold else
                 "Each violin's width shows how the values in that bin are spread (the box marks the middle half, "
                 "the line the mean). With two logs, each violin is split: one log per side."
                 if _violin else "Each bar shows the chosen statistic of the values in that bin.")),
        hist_logs,
        _controls,
        mo.md("  \n".join(f"*{n}*" for n in _notes)),
        _body,
    ])
    return (histogram_page,)


@app.cell
def _(
    compare_page,
    custom_page,
    data_page,
    fleet_page,
    histogram_page,
    map_page,
    mo,
    nav,
    overview_page,
    params_page,
    plot_height,
    range_page,
    telemetry_page,
    theme_toggle,
):
    mo.vstack([
        mo.hstack([nav, mo.hstack([plot_height, theme_toggle], gap=2, align="center")],
                  justify="space-between", align="center"),
        {
            "Overview": overview_page,
            "Telemetry & 3D": telemetry_page,
            "Map": map_page,
            "Binned plot": histogram_page,
            "Custom fields": custom_page,
            "Compare logs": compare_page,
            "Fleet stats": fleet_page,
            "Range calc": range_page,
            "Data": data_page,
            "Parameters": params_page,
        }[nav.value],
    ])
    return


@app.cell
def _(mo):
    # Extra transmitter powers on top of the standard steps, e.g. a radio's actual measured output
    range_extra_powers = mo.ui.text(value="", placeholder="e.g. 1584, 39, 1.6W or 32dBm",
                                    label="Extra power levels (mW, comma-separated; W and dBm also work)")
    return (range_extra_powers,)


@app.cell
def _(dfs, mo, np, range_extra_powers):
    # Common ELRS / Crossfire transmitter power steps
    STANDARD_POWER_LEVELS_MW = [10, 25, 50, 100, 250, 500, 1000, 2000]

    def _parse_power(token):
        """mW from '1584', '1584mW', '1.6W' or '32dBm'; None if it isn't a positive power."""
        t = token.strip().lower().replace(" ", "")
        try:
            if t.endswith("dbm"):
                p = 10 ** (float(t[:-3]) / 10)
            elif t.endswith("mw"):
                p = float(t[:-2])
            elif t.endswith("w"):
                p = float(t[:-1]) * 1000
            else:
                p = float(t)
        except ValueError:
            return None
        return p if p > 0 and np.isfinite(p) else None

    _tokens = [t for t in range_extra_powers.value.split(",") if t.strip()]
    _parsed = {t.strip(): _parse_power(t) for t in _tokens}
    range_bad_powers = [t for t, p in _parsed.items() if p is None]
    # Rounded to 0.1 mW so dBm conversions don't show float noise (32dBm -> 1584.9 mW)
    CUSTOM_POWER_LEVELS_MW = sorted({round(p, 1) for p in _parsed.values() if p is not None} - set(STANDARD_POWER_LEVELS_MW))
    TX_POWER_LEVELS_MW = sorted(set(STANDARD_POWER_LEVELS_MW) | set(CUSTOM_POWER_LEVELS_MW))
    range_ref_power = mo.ui.dropdown(options={f"{p:g} mW": p for p in TX_POWER_LEVELS_MW}, value="100 mW",
                                     label="Reference power")
    range_exponent = mo.ui.slider(2, 4.0, step=0.1, value=2.0, show_value=True,
                                  label="Path-loss exponent (2 = free space, 3–4 = near ground / obstructed)")
    _flown = dfs["derived_home_distance"]["distance_3d_m"].max() if "derived_home_distance" in dfs else 0
    range_ref_distance = mo.ui.number(start=1, stop=100_000, step=10, value=round(_flown) if _flown > 50 else 1000,
                                      label="Range at reference power (m)")
    return (
        CUSTOM_POWER_LEVELS_MW,
        TX_POWER_LEVELS_MW,
        range_bad_powers,
        range_exponent,
        range_ref_distance,
        range_ref_power,
    )


@app.cell
def _(
    CUSTOM_POWER_LEVELS_MW,
    THEME,
    TX_POWER_LEVELS_MW,
    go,
    mo,
    np,
    pd,
    range_bad_powers,
    range_exponent,
    range_extra_powers,
    range_ref_distance,
    range_ref_power,
):
    # Received power falls as distance^n, so for the same receiver sensitivity the range scales
    # as (P / P_ref)^(1/n). In free space (n = 2) every 4x in power (+6 dB) doubles the range.
    _p_ref, _n = range_ref_power.value, range_exponent.value
    _levels = np.array(TX_POWER_LEVELS_MW, dtype=float)
    _curve = np.geomspace(_levels[0], _levels[-1], 200)
    _rel = (_levels / _p_ref) ** (1 / _n)

    _fig = go.Figure()
    _fig.add_trace(go.Scatter(x=_curve, y=(_curve / _p_ref) ** (1 / _n), mode="lines",
                              line=dict(color="#1f77b4", width=2), hoverinfo="skip"))
    _custom = np.isin(_levels, CUSTOM_POWER_LEVELS_MW)
    # Standard steps in blue, the levels typed in under "Extra power levels" in orange
    for _mask, _color, _name in ((~_custom, "#1f77b4", "Standard"), (_custom, "#ff7f0e", "Custom")):
        if not _mask.any():
            continue
        _x, _r = _levels[_mask], _rel[_mask]
        _fig.add_trace(go.Scatter(
            x=_x, y=_r, mode="markers+text", name=_name, text=[f"×{r:.2f}" for r in _r],
            textposition="top left", textfont=dict(size=11, color=THEME["muted"]),
            marker=dict(size=10, color=_color, line=dict(color=THEME["outline"], width=2)),
            customdata=np.column_stack([10 * np.log10(_x), _r * range_ref_distance.value]),
            hovertemplate=("<b>%{x:,.4~g} mW</b> (%{customdata[0]:.1f} dBm)<br>Relative range: ×%{y:.2f}"
                           "<br>Estimated range: %{customdata[1]:,.0f} m<extra></extra>"),
        ))
    _fig.add_hline(y=1, line=dict(color=THEME["muted"], width=1, dash="dot"),
                   annotation_text=f"Reference: {_p_ref:g} mW = {range_ref_distance.value:,.0f} m",
                   annotation_position="bottom right", annotation_font=dict(size=11, color=THEME["muted"]))
    _fig.update_layout(
        template=THEME["template"], height=round(450 * THEME["height"]), showlegend=bool(_custom.any()),
        hovermode="closest", margin=dict(l=60, r=20, t=40, b=40),
        xaxis=dict(type="log", title="Transmit power", tickvals=_levels, ticktext=[f"{p:g} mW" for p in _levels]),
        yaxis=dict(title="Relative range (× reference)", rangemode="tozero"),
    )
    _table = pd.DataFrame({
        "Power (mW)": _levels,
        "Power (dBm)": np.round(10 * np.log10(_levels), 1),
        "Relative range (×)": np.round(_rel, 2),
        "Estimated range (m)": np.round(_rel * range_ref_distance.value).astype(int),
        "Level": np.where(_custom, "Custom", "Standard"),
    })
    range_page = mo.vstack([
        mo.md("### Theoretical range vs transmit power"),
        mo.hstack([range_ref_power, range_ref_distance, range_exponent], justify="start", gap=2, align="center"),
        range_extra_powers,
        mo.callout(f"Couldn't read: {', '.join(range_bad_powers)}. Use mW (e.g. 1584), W (e.g. 1.6W) or dBm (e.g. 32dBm).",
                   kind="warn") if range_bad_powers else mo.md(""),
        _fig,
        mo.ui.table(_table, selection=None, pagination=False, show_column_summaries=False),
        mo.md("*Theoretical link budget only: range ∝ (P / P_ref)^(1/n), assuming the same antennas, receiver "
              "sensitivity and packet rate. The real range is also limited by the vehicle's own transmitter "
              "(telemetry), interference and the Fresnel zone near the ground.*"),
    ])
    return (range_page,)


if __name__ == "__main__":
    app.run()
