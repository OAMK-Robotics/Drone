import time
import cv2
from pathlib import Path
from tello_marker_mvp import flight_orient, correction_rc, RC_PERIOD
import threading
import csv
from datetime import datetime
from djitellopy import Tello

raw_packets=[]
visual_events=[]
rc_events=[]
raw_logging=False
raw_lock=threading.Lock()
original_parse=Tello.parse_state
def timed_parse(data):
    st=original_parse(data)
    st["rx_time"]=time.monotonic()
    with raw_lock:
        if raw_logging:
            raw_packets.append((st["rx_time"],globals().get("phase","SETUP"),dict(st)))
    return st
Tello.parse_state=staticmethod(timed_parse)

import sys
import numpy as np

PAD1_MIN_SCORE = 0.85

def visual_pad1(image,template,min_score=PAD1_MIN_SCORE):
    if isinstance(template,tuple):
        matches=[visual_pad1(image,t,min_score) for t in template]
        return max((m for m in matches if m is not None),key=lambda m:m[0],default=None)
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    best=None
    for scale in np.arange(0.65,1.41,0.05):
        t=cv2.resize(template,None,fx=scale,fy=scale)
        h,w=t.shape
        if h>gray.shape[0] or w>gray.shape[1]: continue
        result=cv2.matchTemplate(gray,t,cv2.TM_CCOEFF_NORMED)
        _,score,_,loc=cv2.minMaxLoc(result)
        x,y=loc
        if best is None or score>best[0]:
            best=(score,x+w/2,y+h/2,x,y,w,h)
    if best is None or best[0]<min_score:
        return None
    return best

def review_pad1():
    folder=Path("captures/mission_pad_flight_20261202_164055")
    takeoff=sorted(folder.glob("*TAKEOFF*M25*.png"))
    hover=sorted(folder.glob("*HOME_HOVER*M25*.png"))
    assert takeoff and hover,"CAPTURES_MISSING"
    ref=cv2.imread(str(takeoff[0]),0)
    template=ref[114:183,44:114]
    selected=[takeoff[0],takeoff[len(takeoff)//2],takeoff[-1],hover[0],hover[len(hover)//2],hover[-1]]
    images=[]
    for i,f in enumerate(selected):
        im=cv2.imread(str(f))
        match=visual_pad1(im,template)
        if match is None:
            raw=visual_pad1(im,template,min_score=0.0)
            score=raw[0] if raw else 0.0
            print("FRAME",i+1,"PAD_NOT_DETECTED","SCORE",round(score,3))
            cv2.putText(im,f"{i+1}: PAD LOST {score:.2f}",(8,20),0,0.5,(0,0,255),1)
            images.append(im)
            continue
        score,cx,cy,x,y,w,h=match
        cv2.rectangle(im,(x,y),(x+w,y+h),(0,255,0),2)
        cv2.circle(im,(int(cx),int(cy)),4,(0,0,255),-1)
        cv2.putText(im,f"{i+1}: {score:.2f}",(8,20),0,0.5,(0,255,255),1)
        print("FRAME",i+1,"PAD_CENTER",round(cx,2),round(cy,2),"SCORE",round(score,3))
        images.append(im)
    board=np.vstack([np.hstack(images[:3]),np.hstack(images[3:])])
    assert cv2.imwrite("pad1_tracker_review.jpg",board)
    print("PASS: Offline visual tracking completed")


def review_relative_position():
    folder=Path("captures/mission_pad_flight_20261202_164055")
    takeoff=sorted(folder.glob("*TAKEOFF*M25*.png"))
    hover=sorted(folder.glob("*HOME_HOVER*M25*.png"))
    ref=cv2.imread(str(takeoff[0]),0)
    template=ref[114:183,44:114]
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
    samples=[]
    for f in takeoff+hover:
        im=cv2.imread(str(f))
        corners,ids,_=detector.detectMarkers(im)
        if ids is None: continue
        hits=[c.reshape(4,2) for c,i in zip(corners,ids.flatten()) if i==25]
        if len(hits)!=1: continue
        c=np.float32(hits[0])
        match=visual_pad1(im,template)
        samples.append((f,c,match))
    valid=[r for r in samples if r[2] is not None]
    assert len(valid)>=12,"INSUFFICIENT_VALID_SAMPLES"
    offsets=[]
    for f,c,m in valid[:10]:
        H=cv2.getPerspectiveTransform(c,unit)
        point=np.float32([[[m[1],m[2]]]])
        offsets.append(cv2.perspectiveTransform(point,H)[0,0])
    offset=np.median(offsets,axis=0)
    print("CALIBRATED_OFFSET",offset)
    errors=[]
    for f,c,m in samples:
        H=cv2.getPerspectiveTransform(unit,c)
        point=np.float32([[offset]])
        x,y=cv2.perspectiveTransform(point,H)[0,0]
        if m is None:
            print("PAD_LOST_ESTIMATE",round(float(x),2),round(float(y),2))
        elif f not in [r[0] for r in valid[:10]]:
            error=float(np.hypot(x-m[1],y-m[2]))
            errors.append(error)
    assert errors,"NO_VALIDATION_SAMPLES"
    print("VALIDATION_SAMPLES",len(errors))
    print("MEAN_ERROR_PX",round(float(np.mean(errors)),2))
    print("MAX_ERROR_PX",round(float(np.max(errors)),2))
    print("PASS: Relative position analysis completed")

if "--review-relative" in sys.argv:
    review_relative_position()
    sys.exit(0)


HOME_OFFSET=np.float32([-1.5501511,0.91578335])
HOME_REF=(116.25,134.75)
HOME_MATRIX=np.array([[-7.6,1.1],[-1.2,8.8]],dtype=float)

PD_HOME_REF = (117.5, 137.0)
PD_HOME_MATRIX = np.array([[-3.15,-0.15],[-0.15,3.15]],dtype=float)
HOME_GAIN=2.0
HOME_DEADBAND=1.5
HOME_MAX_RC=12

def visual_home_position(im,template,detector):
    match=visual_pad1(im,template)
    if match is not None:
        return "DIRECT",match[1],match[2]
    corners,ids,_=detector.detectMarkers(im)
    if ids is None: return None
    hits=[c.reshape(4,2) for c,i in zip(corners,ids.flatten()) if i==25]
    if len(hits)!=1: return None
    unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
    H=cv2.getPerspectiveTransform(unit,np.float32(hits[0]))
    x,y=cv2.perspectiveTransform(np.float32([[HOME_OFFSET]]),H)[0,0]
    if not np.isfinite([x,y]).all(): return None
    return "M25_FALLBACK",float(x),float(y)

TARGET_HEIGHT = 73 if "--home-pd" in sys.argv else 80
HEIGHT_DEADBAND=4
HEIGHT_MAX_RC=8

def vertical_rc(tof):
    error=TARGET_HEIGHT-tof
    if abs(error)<=HEIGHT_DEADBAND: return 0
    speed=min(HEIGHT_MAX_RC,max(7,int(abs(error)*0.8)))
    return speed if error>0 else -speed

def visual_home_rc(pos):
    if pos is None: return 0,0
    source,x,y=pos
    error=np.array([x,y])-np.array(HOME_REF)
    displacement=np.linalg.solve(HOME_MATRIX,error)
    def correction(cm):
        if abs(cm)<=HOME_DEADBAND: return 0
        return int(np.clip(round(-HOME_GAIN*cm),-HOME_MAX_RC,HOME_MAX_RC))
    return correction(displacement[0]),correction(displacement[1])


HOME_PD_KP=0.8
HOME_PD_KD=1.0


def visual_home_velocity(samples):
    if len(samples)<3: return None
    recent=samples[-3:]
    if any(pos is None or pos[0]!="DIRECT" for t,pos in recent): return None
    t=np.array([stamp for stamp,pos in recent],dtype=float)
    xy=np.array([pos[1:] for stamp,pos in recent],dtype=float)
    if not np.isfinite(t).all() or not np.isfinite(xy).all(): return None
    dt=np.diff(t)
    if np.any(dt<=0) or np.any(dt>0.4): return None
    t=t-t.mean()
    pixel_velocity=(t@xy)/(t@t)
    velocity=np.linalg.solve(PD_HOME_MATRIX,pixel_velocity)
    return velocity


HOME_M24_OFFSET=np.float32([2.236703,0.8200085])

def combined_pd_tracker(im,template,detector,stamp,histories):
    allow_m24=False
    sources=("DIRECT","M24") if allow_m24 else ("DIRECT",)
    if not allow_m24: histories.pop("M24",None)
    positions={}
    match=visual_pad1(im,template)
    if match is not None:
        positions["DIRECT"]=np.array(match[1:3])
    if allow_m24:
        corners,ids,_=detector.detectMarkers(im)
        hits=[] if ids is None else [c.reshape(4,2) for c,i in zip(corners,ids.flatten()) if i==24]
        if len(hits)==1:
            unit=np.float32([[0,0],[1,0],[1,1],[0,1]])
            H=cv2.getPerspectiveTransform(unit,np.float32(hits[0]))
            if np.isfinite(H).all() and abs(np.linalg.det(H))>=1e-9:
                pos=cv2.perspectiveTransform(HOME_M24_OFFSET.reshape(1,1,2),H)[0,0]
                if np.isfinite(pos).all(): positions["M24"]=pos
    ready={}
    for source in sources:
        h=histories.setdefault(source,[])
        if source not in positions:
            h.clear()
            continue
        if h and not 0<stamp-h[-1][0]<=0.4: h.clear()
        h.append((stamp,("DIRECT",*positions[source])))
        del h[:-3]
        velocity=visual_home_velocity(h)
        if velocity is not None: ready[source]=velocity
    for source in sources:
        if source in ready:
            position=(source,*positions[source])
            velocity=ready[source]
            command=visual_home_pd_rc(position,velocity)
            return source,position,velocity,command
    return "UNAVAILABLE",None,None,(0,0)

def visual_home_pd_rc(pos,velocity):
    if pos is None or velocity is None: return 0,0
    error=np.linalg.solve(PD_HOME_MATRIX,np.array(pos[1:])-np.array(PD_HOME_REF))
    v=np.asarray(velocity,dtype=float)
    if v.shape!=(2,) or not np.isfinite(v).all() or not np.isfinite(error).all(): return 0,0
    proportional=np.where(np.abs(error)<=HOME_DEADBAND,0,-HOME_PD_KP*error)
    derivative=np.where(np.abs(v)<=1.0,0.0,-HOME_PD_KD*v)
    result=np.clip(np.rint(proportional+derivative),-HOME_MAX_RC,HOME_MAX_RC)
    return int(result[0]),int(result[1])

def review_visual_control():
    folder=Path("captures/mission_pad_flight_20261202_164055")
    ref=sorted(folder.glob("*TAKEOFF*M25*.png"))[0]
    template=cv2.imread(str(ref),0)[114:183,44:114]
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    files=sorted(folder.glob("*HOME_HOVER*.png"))
    assert files,"CAPTURES_MISSING"
    counts={"DIRECT":0,"M25_FALLBACK":0,"LOST":0}
    for f in files:
        im=cv2.imread(str(f))
        pos=visual_home_position(im,template,detector)
        lr,fb=visual_home_rc(pos)
        source=pos[0] if pos else "LOST"
        counts[source]+=1
        print("SOURCE",source,"POSITION",pos,"RC",lr,fb)
    print("SUMMARY",counts)
    print("PASS: Offline visual feedback completed")

if "--review-visual-control" in sys.argv:
    review_visual_control()
    sys.exit(0)

if "--review-pad1" in sys.argv:
    review_pad1()
    sys.exit(0)


home_files=sorted(Path("captures/mission_pad_flight_20261202_164055").glob("*TAKEOFF*M25*.png"))
home_template=cv2.imread(str(home_files[0]),0)[114:183,44:114]
home_b_files=sorted(Path("captures/mission_pad_flight_20261204_153328").glob("*HOME_HOVER*.png"))
assert home_b_files,"SECOND_TEMPLATE_IMAGE_MISSING"
home_b_image=cv2.imread(str(home_b_files[0]),0)
assert home_b_image is not None
home_template_b=home_b_image[127:186,91:151].copy()
assert home_template_b.shape==(59,60)
if "--home-pd" in sys.argv:
    if "--home-only" not in sys.argv or any(x in sys.argv for x in ("--ground-log","--neutral-only","--probe-lr","--probe-left")):
        raise SystemExit("HOME_PD_REQUIRES_HOME_ONLY")

latest_home=None
latest_pd=None
pd_flight_histories={}
pd_shadow_histories={}
pd_shadow_previous=None


def calibrate_home_camera():
    drone=Tello(host="192.168.1.63")
    results={}
    try:
        drone.connect()
        drone.set_video_direction(Tello.CAMERA_DOWNWARD)
        drone.streamon()
        reader=drone.get_frame_read()
        cal_detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        for direction in ("CENTER","RIGHT","LEFT","FORWARD","BACKWARD","CENTER_REPEAT"):
            input(f"Position: {direction}. Move DRONE 5 cm from CENTER. Keep PAD FIXED. Hold level at 80 cm. Press ENTER.")
            samples=[]
            sources={"DIRECT":0,"M25_FALLBACK":0}
            previous=None
            best_score=0.0
            frames=0
            shapes=set()
            deadline=time.monotonic()+15
            while len(samples)<7 and time.monotonic()<deadline:
                raw=reader.frame
                shapes.add(str(getattr(raw,"shape",None)))
                if raw is previous or getattr(raw,"shape",None)!=(720,320,3):
                    time.sleep(0.05)
                    continue
                previous=raw
                im=flight_orient(raw)
                frames+=1
                if frames==1:
                    cv2.imwrite(f"calibration_fixed_{direction}.jpg",im)
                m=visual_pad1(im,(home_template,home_template_b),min_score=0.0)
                if m is not None: best_score=max(best_score,m[0])
                pos=("DIRECT",m[1],m[2]) if m is not None and m[0]>=PAD1_MIN_SCORE else None
                if pos is not None:
                    source,x,y=pos
                    sources[source]+=1
                    samples.append([x,y])
                    print(direction,source,round(x,2),round(y,2),flush=True)
                time.sleep(0.1)
            print("FRAMES",frames,"SHAPES",shapes)
            print("BEST_SCORE",round(best_score,3),"SOURCES",sources)
            assert len(samples)==7,"PAD_TRACKING_FAILED "+direction
            results[direction]=np.median(samples,axis=0)
            print(direction,results[direction],"STD",np.std(samples,axis=0),flush=True)
        center=results["CENTER"]
        right=(results["RIGHT"]-results["LEFT"])/10
        forward=(results["FORWARD"]-results["BACKWARD"])/10
        J=np.column_stack((right,forward))
        print("HOME_REFERENCE",center)
        print("RIGHT_DELTA",results["RIGHT"]-center)
        print("LEFT_DELTA",results["LEFT"]-center)
        print("FORWARD_DELTA",results["FORWARD"]-center)
        print("BACKWARD_DELTA",results["BACKWARD"]-center)
        print("CENTER_REPEAT_ERROR",np.linalg.norm(results["CENTER_REPEAT"]-center))
        print("CAMERA_MATRIX",J.tolist())
        print("MATRIX_CONDITION",np.linalg.cond(J))
        print("CALIBRATION_CAPTURE_COMPLETE")
    finally:
        try: drone.streamoff()
        finally: drone.end()

if "--calibrate-home" in sys.argv:
    calibrate_home_camera()
    sys.exit(0)

d = Tello(host="192.168.1.63")
stop = threading.Event()
phase = "GROUND"
attempted = False
worker = None

filename = datetime.now().strftime(
    "mission_pad_flight_%Y%m%d_%H%M%S.csv"
)

fields = [
    "mid", "x", "y", "z", "tof", "h",
    "vgx", "vgy", "vgz",
    "agx", "agy", "agz",
    "pitch", "roll", "yaw", "bat"
]


folder = Path("captures") / Path(filename).stem
folder.mkdir(parents=True, exist_ok=True)
detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
previous_raw = None
latest_marker = None
def capture():
    global previous_raw, latest_marker
    stage = phase
    if stage not in ("TAKEOFF", "AIRBORNE", "MOVE_RIGHT20", "JUNCTION", "FORWARD20", "ACQUIRE_PAD3", "APPROACH_PAD3", "DESCEND_PAD3", "DESTINATION_HOVER", "RETURN_HOME", "HOME_HOVER", "LANDING", "GROUND_LOG"): return
    raw = reader.frame
    if raw is previous_raw or getattr(raw, "shape", None) != (720, 320, 3): return
    previous_raw = raw
    image = flight_orient(raw)
    global latest_home, pd_shadow_previous, latest_pd
    if stage in ("HOME_HOVER","GROUND_LOG") or (stage=="TAKEOFF" and "--home-pd" in sys.argv):
        frame_time=time.monotonic()

        if stage=="GROUND_LOG" and "--pd-shadow" in sys.argv:
            source,position,velocity,cmd=combined_pd_tracker(image,(home_template,home_template_b),detector,frame_time,pd_shadow_histories)
            latency=(time.monotonic()-frame_time)*1000
            if source=="UNAVAILABLE":
                pd_shadow_previous=None
                print("PD_SHADOW UNAVAILABLE","MS",round(latency,1),flush=True)
            else:
                if pd_shadow_previous is not None:
                    prev_source,prev_pos,prev_cmd=pd_shadow_previous
                    if source!=prev_source:
                        jump=float(np.linalg.norm(np.array(position[1:])-np.array(prev_pos[1:])))
                        delta=np.array(cmd)-np.array(prev_cmd)
                        print("PD_SOURCE_SWITCH",prev_source,"TO",source,"POSITION_DELTA_PX",round(jump,2),"RC_DELTA",delta.tolist(),flush=True)
                pd_shadow_previous=(source,position,cmd)
                print("PD_SHADOW",source,"POS",position[1:],"VEL",np.round(velocity,2),"PD",cmd,"MS",round(latency,1),flush=True)
        elif stage in ("TAKEOFF","HOME_HOVER") and "--home-pd" in sys.argv:
            ready=True
            if stage=="TAKEOFF":
                st=dict(d.get_current_state())
                tof=st.get("tof",-1)
                age=time.monotonic()-st.get("rx_time",0)
                ready=0<=age<=0.3 and TARGET_HEIGHT-HEIGHT_DEADBAND<=tof<=84
            if not ready:
                pd_flight_histories.clear()
                latest_pd=None
                position=None
            else:
                source,position,velocity,cmd=combined_pd_tracker(image,(home_template,home_template_b),detector,frame_time,pd_flight_histories)
                latest_pd=(frame_time,position,velocity,cmd)
                if stage=="TAKEOFF" and position is not None:
                    print("PD_TAKEOFF_READY",source,"POS",position[1:],"VEL",np.round(velocity,2),"CALCULATED_RC",cmd,flush=True)
        else:
            position=visual_home_position(image,(home_template,home_template_b),detector)
        latest_home=(frame_time,position)
        with raw_lock:
            if raw_logging:
                visual_events.append((frame_time,time.monotonic(),stage,position))
    corners, ids, _ = detector.detectMarkers(image)
    found = [] if ids is None else ids.flatten().tolist()
    points = [c.reshape(-1, 2).mean(axis=0).tolist() for i,c in zip(found,corners) if i == 25]
    latest_marker = (time.monotonic(), stage, points)
    tag = "M25" if points else "MISS"
    path = folder / f"{time.monotonic_ns()}_{stage}_{tag}.png"
    if not cv2.imwrite(str(path), image): raise RuntimeError("SAVE_FAILED")
    print("CAMERA", stage, "IDS:", found, "M25:", points, flush=True)


def record():
    start = time.monotonic()

    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["time_s", "phase"] + fields)

        while not stop.is_set():
            s = dict(d.get_current_state())

            row = [
                round(time.monotonic() - start, 3),
                phase
            ] + [s.get(k) for k in fields]

            writer.writerow(row)
            f.flush()

            print(
                phase,
                "MID:", s.get("mid"),
                "XYZ:", (s.get("x"), s.get("y"), s.get("z")),
                "TOF:", s.get("tof"),
                flush=True
            )

            try:
                capture()
            except Exception as e:
                print(repr(e), flush=True)
            stop.wait(0.1)

try:
    d.connect()
    battery = d.get_battery()
    print("BATTERY:", battery)

    if battery < 50:
        raise RuntimeError("LOW_BATTERY")

    d.enable_mission_pads()
    d.set_mission_pad_detection_direction(0)
    d.set_speed(10)

    if "--ground-log" not in sys.argv:
        input("Verify protected flight area. Press ENTER to fly.")

    d.set_video_direction(Tello.CAMERA_DOWNWARD)
    d.streamon()
    reader = d.get_frame_read()
    worker = threading.Thread(target=record)

    original_send_without_return=d.send_command_without_return
    def logged_send(command,*args,**kwargs):
        if command.startswith("rc "):
            with raw_lock:
                if raw_logging:
                    rc_events.append((time.monotonic(),phase,command))
        return original_send_without_return(command,*args,**kwargs)
    d.send_command_without_return=logged_send
    raw_logging=True
    worker.start()

    if "--ground-log" in sys.argv:
        assert not attempted
        phase="GROUND_LOG"
        print("GROUND_LOG_START",flush=True)
        time.sleep(20 if "--pd-shadow" in sys.argv else 8)
        print("GROUND_LOG_COMPLETE",flush=True)
        raise SystemExit(0)

    phase = "TAKEOFF"
    attempted = True
    d.takeoff()

    phase = "AIRBORNE"
    state = dict(d.get_current_state())
    if state.get("mid") != 1: raise RuntimeError("PAD_1_NOT_DETECTED")
    z = int(state["z"])
    if not 60 <= z <= 95: raise RuntimeError("INVALID_PAD_HEIGHT")
    PERIOD = 0.15
    SPEED = 10
    HOVER_SECONDS = 3.0
    last_pose = {}
    height = d.get_current_state()["tof"]

    def neutral():
        d.send_rc_control(0,0,0,0)

    def state():
        st = dict(d.get_current_state())
        if time.monotonic()-st.get("rx_time",0)>0.5:
            raise RuntimeError("TELEMETRY_LOST")
        return st

    def pulse(lr,fb):
        st = state()
        if abs(st["tof"]-height)>25:
            neutral()
            raise RuntimeError("HEIGHT_REFERENCE_LOST")
        try:
            d.send_rc_control(int(lr),int(fb),0,0)
            time.sleep(PERIOD)
        finally:
            neutral()

    def destination():
        mid = state().get("mid")
        return mid if mid in (3,7) else None

    def pose(mid):
        st = state()
        if st.get("mid")!=mid: return None
        pos = (st["x"],st["y"],st["z"])
        if abs(pos[2]-st["tof"])>15: return None
        now = time.monotonic()
        prev = last_pose.get(mid)
        if prev is None or prev[0]!=pos:
            last_pose[mid]=(pos,now)
        if now-last_pose[mid][1]>1.0: return None
        return pos

    def rc(error,deadband=5):
        if abs(error)<=deadband: return 0
        speed = min(12,max(7,int(abs(error)*0.7)))
        return speed if error>0 else -speed

    def hover_pad(mid,seconds):
        deadline = time.monotonic()+seconds+5
        centered = None
        previous = None
        while time.monotonic()<deadline:
            pos = pose(mid)
            if pos is None:
                centered = None
                neutral()
                time.sleep(PERIOD)
                continue
            x,y,z = pos
            lr,fb = rc(y),rc(-x)
            print("PAD_FEEDBACK",mid,pos,"RC",lr,fb,flush=True)
            if lr==0 and fb==0:
                if centered is None: centered=time.monotonic()
                if time.monotonic()-centered>=seconds:
                    neutral()
                    return True
            else: centered=None
            if pos!=previous: pulse(lr,fb)
            else: neutral(); time.sleep(PERIOD)
            previous=pos
        neutral()
        return False

    def marker25():
        m = latest_marker
        if m is None: return None
        if time.monotonic()-m[0]>0.4: return None
        if len(m[2])!=1: return None
        return m[2][0]

    def hold_visual_home(seconds):
        deadline=time.monotonic()+seconds+5
        centered=None
        previous_frame=None
        response=None
        previous_source=None
        use_pd="--home-pd" in sys.argv
        try:
            while time.monotonic()<deadline:
                pd_obs=latest_pd if use_pd else None
                obs=(None if pd_obs is None else pd_obs[:2]) if use_pd else latest_home
                st=state()
                if abs(st["tof"]-height)>25:
                    raise RuntimeError("HEIGHT_REFERENCE_LOST")
                if obs is None or time.monotonic()-obs[0]>0.4 or obs[1] is None:
                    centered=None
                    if use_pd: response=None
                    neutral()
                    time.sleep(PERIOD)
                    continue
                stamp,pos=obs
                lr,fb=pd_obs[3] if use_pd else visual_home_rc(pos)
                ud=vertical_rc(st["tof"])
                if use_pd and (lr!=0 or fb!=0 or ud!=0): centered=None
                if stamp!=previous_frame:
                    print("VISUAL_HOME",pos,"RC",lr,fb,ud,"TOF",st["tof"],flush=True)
                    previous_frame=stamp
                    if use_pd and pos[0]!=previous_source:
                        response=None
                        centered=None
                        previous_source=pos[0]
                    error=float(np.linalg.norm(np.array(pos[1:])-np.array((PD_HOME_REF if use_pd else HOME_REF))))
                    if lr!=0 or fb!=0:
                        if response is None:
                            response=(stamp,error)
                        elif stamp-response[0]>=0.6:
                            improvement=response[1]-error
                            print("RESPONSE_CHECK","BEFORE",round(response[1],2),"NOW",round(error,2),"IMPROVEMENT",round(improvement,2),flush=True)
                            if improvement<2.0:
                                neutral()
                                raise RuntimeError("CORRECTION_NOT_EFFECTIVE")
                            response=(stamp,error)
                    else:
                        response=None
                    settled=True
                    if use_pd:
                        e=np.linalg.solve((PD_HOME_MATRIX if use_pd else HOME_MATRIX),np.array(pos[1:])-np.array((PD_HOME_REF if use_pd else HOME_REF)))
                        settled=bool(np.all(np.abs(e)<=HOME_DEADBAND) and np.linalg.norm(pd_obs[2])<=1.0)
                    if lr==0 and fb==0 and ud==0 and pos[0]=="DIRECT" and settled:
                        if centered is None: centered=stamp
                        if stamp-centered>=seconds: return True
                    else: centered=None
                d.send_rc_control(lr,fb,ud,0)
                time.sleep(PERIOD)
            return False
        finally:
            neutral()
    phase="HOME_HOVER"
    if "--probe-lr" in sys.argv or "--probe-left" in sys.argv:
        probe_lr=-10 if "--probe-left" in sys.argv else 10
        def probe_check():
            st=state()
            if not 70<=st["tof"]<=95 or abs(st["tof"]-height)>25:
                raise RuntimeError("PROBE_HEIGHT_INVALID")
            return st

        def observe(label,seconds):
            samples=[]
            previous=None
            start=time.monotonic()
            while time.monotonic()-start<seconds:
                neutral()
                st=probe_check()
                obs=latest_home
                if obs and obs[0]>=start and time.monotonic()-obs[0]<=0.4:
                    stamp,pos=obs
                    if pos and pos[0]=="DIRECT" and stamp!=previous:
                        samples.append(pos[1:])
                        previous=stamp
                        print(label,stamp,pos,"TOF",st["tof"],flush=True)
                time.sleep(PERIOD)
            assert len(samples)>=3,"INSUFFICIENT_DIRECT_SAMPLES"
            return np.array(samples,dtype=float)

        try:
            before=observe("BASELINE",1.2)
            drift=before[-1]-before[0]
            print("BASELINE_DRIFT",drift,flush=True)
            if np.linalg.norm(drift)>12:
                raise RuntimeError("EXCESSIVE_BASELINE_DRIFT")
            print("LR_PROBE_START",probe_lr,flush=True)
            try:
                for _ in range(2):
                    probe_check()
                    obs=latest_home
                    if not obs or time.monotonic()-obs[0]>0.4 or not obs[1] or obs[1][0]!="DIRECT":
                        raise RuntimeError("PROBE_TRACKING_LOST")
                    x,y=obs[1][1:]
                    if not (55<=x<=185 and 60<=y<=260):
                        raise RuntimeError("PROBE_OUTSIDE_IMAGE_REGION")
                    d.send_rc_control(probe_lr,0,0,0)
                    time.sleep(PERIOD)
            finally:
                neutral()
            after=observe("AFTER_LEFT" if probe_lr<0 else "AFTER_RIGHT",1.2)
            print("BEFORE_POSITION",before[-1])
            print("AFTER_POSITION",after[-1])
            print("OBSERVED_DISPLACEMENT",after[-1]-before[-1])
            print("LR_PROBE_COMPLETE",flush=True)
        finally:
            neutral()
        raise SystemExit(0)
    if "--neutral-only" in sys.argv:
        deadline=time.monotonic()+1.0
        while time.monotonic()<deadline:
            neutral()
            st=state()
            print("NEUTRAL_TEST",latest_home,"TOF",st["tof"],flush=True)
            if abs(st["tof"]-height)>25:
                raise RuntimeError("HEIGHT_REFERENCE_LOST")
            time.sleep(PERIOD)
        print("NEUTRAL_TEST_COMPLETE",flush=True)
        raise SystemExit(0)
    if not hold_visual_home(1.0):
        raise RuntimeError("HOME_STABILIZATION_FAILED")
    print("PAD1_STABILIZED",flush=True)
    if "--home-only" in sys.argv:
        print("HOME_ONLY_TEST_COMPLETE",flush=True)
        raise SystemExit(0)

    phase="MOVE_RIGHT20"
    target=None
    junction=False
    centered=None
    previous_frame=None
    deadline=time.monotonic()+5
    try:
        while time.monotonic()<deadline:
            target=destination()
            if target: break
            st=state()
            if abs(st["tof"]-height)>25:
                raise RuntimeError("HEIGHT_REFERENCE_LOST")
            m=latest_marker
            if m is None or m[1]!=phase or time.monotonic()-m[0]>0.4 or len(m[2])!=1:
                centered=None
                neutral()
                time.sleep(PERIOD)
                continue
            stamp=m[0]
            mx,my=m[2][0]
            lr,fb=visual_home_rc(("M25",mx,my))
            ud=vertical_rc(st["tof"])
            if stamp!=previous_frame:
                print("M25_FEEDBACK",mx,my,"RC",lr,fb,ud,"TOF",st["tof"],flush=True)
                previous_frame=stamp
                if lr==0 and fb==0 and ud==0:
                    if centered is None: centered=stamp
                    if stamp-centered>=0.45:
                        junction=True
                        print("M25_CENTERED",flush=True)
                        break
                else: centered=None
            d.send_rc_control(lr,fb,ud,0)
            time.sleep(PERIOD)
    finally:
        neutral()

    if target is None and not junction:
        raise RuntimeError("JUNCTION_POSITION_UNRESOLVED")

    if target is None:
        phase="FORWARD20"
        deadline=time.monotonic()+3.5
        try:
            while time.monotonic()<deadline:
                target=destination()
                if target: break
                st=state()
                if abs(st["tof"]-height)>25:
                    raise RuntimeError("HEIGHT_REFERENCE_LOST")
                m=latest_marker
                if m is None or m[1]!=phase or time.monotonic()-m[0]>0.4 or len(m[2])!=1:
                    neutral()
                    time.sleep(PERIOD)
                    continue
                mx,my=m[2][0]
                lr,_=visual_home_rc(("M25",mx,my))
                ud=vertical_rc(st["tof"])
                print("FORWARD_FEEDBACK",mx,my,"RC",lr,SPEED,ud,"TOF",st["tof"],flush=True)
                d.send_rc_control(lr,SPEED,ud,0)
                time.sleep(PERIOD)
        finally:
            neutral()

    target=target or destination()
    if target:
        phase="DESTINATION_HOVER"
        print("DESTINATION_DETECTED",target,flush=True)
        if not hover_pad(target,HOVER_SECONDS):
            raise RuntimeError("DESTINATION_HOVER_FAILED")
        print("DESTINATION_HOVER_COMPLETE",target,flush=True)

    phase="RETURN_HOME"
    deadline=time.monotonic()+3.5
    while time.monotonic()<deadline:
        if pose(1) is not None: break
        detected=destination()
        if target is None and detected is not None:
            target=detected
            if not hover_pad(target,HOVER_SECONDS):
                raise RuntimeError("DESTINATION_HOVER_FAILED")
        m=marker25()
        if m is not None:
            mx,my=m
            lr=rc((mx-130)*0.35,3)
            fb=rc((160-my)*0.35,5)
            if lr==0 and fb==0: break
            pulse(lr,fb)
        elif target is not None and pose(target) is not None:
            pulse(0,-SPEED)
        else: break
    neutral()

    deadline=time.monotonic()+3.0
    while time.monotonic()<deadline:
        if pose(1) is not None: break
        m=marker25()
        if m is None: break
        pulse(-SPEED,rc((160-m[1])*0.35,5))
    neutral()

    phase="HOME_HOVER"
    if not hover_pad(1,1.0):
        raise RuntimeError("HOME_NOT_CONFIRMED")
    print("MISSION_COMPLETE_HOME_CENTERED",flush=True)
finally:
    try:
        if attempted:
            phase = "LANDING"
            d.land()
            print("LAND_ACK")
    finally:
        stop.set()
        if worker is not None:
            worker.join()

        try:
            d.end()
        finally:
            with raw_lock:
                raw_logging=False
                packets=raw_packets.copy()
                commands=rc_events.copy()
                vision=visual_events.copy()
            raw_file=Path(filename).with_name("raw_telemetry_"+Path(filename).name)
            rc_file=Path(filename).with_name("rc_events_"+Path(filename).name)
            with raw_file.open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["rx_monotonic_s","phase"]+fields)
                for t,ph,st in packets:
                    w.writerow([t,ph]+[st.get(k) for k in fields])
            with rc_file.open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["command_monotonic_s","phase","command"])
                w.writerows(commands)
            print("RAW_PACKETS:",len(packets),"CSV:",raw_file)
            print("RC_EVENTS:",len(commands),"CSV:",rc_file)

            visual_file=Path(filename).with_name("visual_events_"+Path(filename).name)
            with visual_file.open("w",newline="") as f:
                w=csv.writer(f)
                w.writerow(["frame_time","processed_time","phase","source","cx","cy","latency_ms"])
                for t,end,ph,pos in vision:
                    source,x,y=pos if pos is not None else ("LOST",None,None)
                    w.writerow([t,end,ph,source,x,y,(end-t)*1000])
            print("VISUAL_EVENTS:",len(vision),"CSV:",visual_file)
            print("CSV:",filename)
