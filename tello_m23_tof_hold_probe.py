"""DJI Tello: supervised takeoff + at most two 20cm descents, synchronized Marker23/ToF logging.

NO horizontal corrections. Brief passive hover probe after descent.
NO guaranteed 40cm height or boundary containment.
Run ONLY with a physically verified clear recovery area and trained spotter.
Uses existing motor_response_v11_m23_right_error_probe.py for verified camera orientation/marker detection.

  python -B tello_m23_tof_hold_probe.py --self-test
  python -B tello_m23_tof_hold_probe.py --fly
"""
from __future__ import annotations
import argparse
import csv
import threading
import time
from datetime import datetime
from pathlib import Path

HOST='192.168.1.63'
BATTERY_MIN=55
SAMPLE_S=0.15
HOLD_S=1.5


def first_gate(t0):
    return isinstance(t0, int) and 70 <= t0 <= 95


def second_gate(t0,t1):
    return first_gate(t0) and isinstance(t1,int) and 56 <= t1 <= 72 and 8 <= t0-t1 <= 28


def hold_height_gate(t):
    return isinstance(t,int) and 40 <= t <= 55


def self_test():
    assert first_gate(82) and not first_gate(10) and not first_gate(110)
    assert second_gate(82,65)
    assert not second_gate(82,82)
    assert not second_gate(82,47)
    assert not second_gate(82,74)
    assert not second_gate(82,50)
    assert hold_height_gate(44) and hold_height_gate(51) and not hold_height_gate(38) and not hold_height_gate(60)
    print('PASS: conservative TOF descent + short hold gates; NO NETWORK, NO FLIGHT')


def run():
    import cv2
    from djitellopy import Tello
    import motor_response_v11_m23_right_error_probe as v11

    out=Path('captures')/f'm23_tof_descent_{datetime.now():%Y%m%d_%H%M%S}'
    out.mkdir(parents=True,exist_ok=False)
    fh=(out/'observations.csv').open('w',encoding='utf-8',newline='')
    csvout=csv.writer(fh)
    csvout.writerow(('elapsed_s','phase','event','tof_cm','sdk_height_cm','marker23_x','marker23_y','marker25_x','marker25_y','detail'))
    lock=threading.Lock()
    start=time.monotonic()
    stop=threading.Event()
    state={'phase':'PREP'}
    errors=[]
    observations=[]
    d=Tello(host=HOST)
    connected=False
    streaming=False
    attempted=False
    worker=None

    def emit(event,detail='',tof=None,h=None,markers=None):
        markers=markers or {}
        p23=markers.get(23);p25=markers.get(25)
        row=(f'{time.monotonic()-start:.3f}',state['phase'],event,
             '' if tof is None else tof,'' if h is None else h,
             '' if p23 is None else round(p23[0],2),'' if p23 is None else round(p23[1],2),
             '' if p25 is None else round(p25[0],2),'' if p25 is None else round(p25[1],2),detail)
        with lock:
            csvout.writerow(row);fh.flush()

    def phase(p):
        state['phase']=p
        emit('PHASE',p)

    def tof():
        try:return d.get_distance_tof()
        except Exception:return None

    def height():
        try:return d.get_height()
        except Exception:return None

    def recorder(reader,detector):
        count=0
        while not stop.is_set():
            tick=time.monotonic()
            try:
                frame=v11.orient(reader.frame)
                markers=v11.detect_both(frame,detector)
                sensor_tof=tof()
                emit('FRAME',tof=sensor_tof,h=height(),markers=markers)
                if state['phase']=='HOLD_45':
                    observations.append((time.monotonic()-start,sensor_tof,markers.get(23)))
                count+=1
                if count%7==0:
                    print('TRACK',state['phase'],'TOF',tof(),'M23',markers.get(23),'M25',markers.get(25),flush=True)
            except Exception as e:
                errors.append(repr(e));stop.set()
                print('RECORDER FAILED:',e,flush=True)
                return
            stop.wait(max(0,SAMPLE_S-(time.monotonic()-tick)))

    def ensure_recorder():
        if errors or worker is None or not worker.is_alive():
            raise RuntimeError('camera recorder unavailable: '+str(errors))

    try:
        d.connect();connected=True
        b=d.get_battery()
        print('BATTERY',b,flush=True)
        emit('BATTERY',str(b))
        if not isinstance(b,(int,float)) or b<BATTERY_MIN:
            raise RuntimeError('LOW/INVALID BATTERY: NO FLIGHT')
        d.set_video_direction(Tello.CAMERA_DOWNWARD)
        d.streamon();streaming=True
        reader=d.get_frame_read()
        detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
        preview=None
        for _ in range(20):
            time.sleep(.25)
            try:
                p=v11.orient(reader.frame)
                if p.std()>10 and p.max()>=15:
                    preview=p;break
            except Exception:
                pass
        if preview is None or not cv2.imwrite(str(out/'preflight.png'),preview):
            raise RuntimeError('NO VALID CAMERA PREVIEW: NO FLIGHT')
        print('PREFLIGHT',out/'preflight.png',flush=True)
        print('This will TAKE OFF and may exceed 1m / drift during firmware takeoff.',flush=True)
        print('Physical clearance + supervisor emergency procedure required. No horizontal correction.',flush=True)
        consent=input('Only if safe open recovery area is independently verified, type SAFE-AREA-VERIFIED: ').strip()
        if consent!='SAFE-AREA-VERIFIED':
            print('CANCELLED');return
        worker=threading.Thread(target=recorder,args=(reader,detector),daemon=True)
        worker.start()
        time.sleep(.40)
        ensure_recorder()
        phase('TAKEOFF')
        attempted=True
        emit('TAKEOFF_SENT')
        d.takeoff()
        emit('TAKEOFF_ACK')
        ensure_recorder()
        t0=tof()
        print('TAKEOFF_TOF',t0,'SDK_HEIGHT',height(),flush=True)
        emit('TAKEOFF_TOF',tof=t0,h=height())
        if not first_gate(t0):
            print('STOP: ToF outside 70..95cm; no descent',flush=True)
            return
        phase('DOWN_1')
        emit('DOWN_20_SENT')
        d.move_down(20)
        emit('DOWN_20_ACK')
        time.sleep(.35)
        ensure_recorder()
        t1=tof()
        print('AFTER_DOWN_1',t1,'CHANGE',None if t1 is None else t0-t1,flush=True)
        emit('AFTER_DOWN_1',tof=t1,h=height())
        if not second_gate(t0,t1):
            print('STOP: first descent not within validation gate; no second command',flush=True)
            return
        phase('DOWN_2')
        emit('DOWN_20_SENT')
        d.move_down(20)
        emit('DOWN_20_ACK')
        time.sleep(.35)
        ensure_recorder()
        t2=tof()
        print('FINAL_TOF',t2,'TARGET_40_ERROR',None if t2 is None else t2-40,flush=True)
        emit('FINAL_TOF',tof=t2,h=height())
        if not hold_height_gate(t2):
            print('SKIP HOLD: final ToF outside 40..55cm',flush=True)
            return
        # No lateral movement command: only observe short passive flight segment.
        d.send_rc_control(0,0,0,0)
        phase('HOLD_45')
        deadline=time.monotonic()+HOLD_S
        lost=0
        while time.monotonic()<deadline:
            time.sleep(.15)
            ensure_recorder()
            tnow=tof()
            if not isinstance(tnow,int) or not 37<=tnow<=60:
                print('ABORT HOLD: ToF out of 37..60cm',tnow,flush=True)
                emit('HOLD_ABORT','TOF_INVALID_OR_OUTSIDE',tof=tnow)
                break
            if observations:
                last=observations[-1]
                if last[2] is None: lost+=1
                else: lost=0
                if lost>=3:
                    print('ABORT HOLD: M23 marker lost',flush=True)
                    emit('HOLD_ABORT','M23_LOST',tof=tnow)
                    break
        valid=[(t,h,p) for t,h,p in observations if p is not None]
        if len(valid)>=2:
            first=valid[0];last=valid[-1]
            print('HOLD_SAMPLES',len(valid),'M23_X',round(first[2][0],2),'->',round(last[2][0],2),
                  'M23_Y',round(first[2][1],2),'->',round(last[2][1],2),
                  'TOF',first[1],'->',last[1],flush=True)
            emit('HOLD_SUMMARY',f'M23 dx={last[2][0]-first[2][0]:.2f} px dy={last[2][1]-first[2][1]:.2f} px; samples={len(valid)}',tof=tof(),h=height())
        else:
            print('HOLD INSUFFICIENT MARKER DATA',len(valid),flush=True)
            emit('HOLD_SUMMARY',f'insufficient_marker_frames={len(valid)}',tof=tof(),h=height())
    except KeyboardInterrupt:
        print('INTERRUPTED: landing attempt',flush=True)
        emit('INTERRUPTED')
    except Exception as e:
        print('STOP:',repr(e),flush=True)
        emit('STOP',repr(e))
    finally:
        if attempted:
            phase('LANDING')
            try:
                d.send_rc_control(0,0,0,0)
                emit('NEUTRAL_SENT')
            except Exception as e:
                emit('NEUTRAL_FAILED',repr(e))
            try:
                emit('LAND_SENT')
                d.land()
                emit('LAND_ACK')
                print('LAND ACK: VERIFY PHYSICAL TOUCHDOWN',flush=True)
            except BaseException as e:
                print('LAND NOT CONFIRMED:',repr(e),flush=True)
                emit('LAND_FAILED',repr(e))
        stop.set()
        if worker:worker.join(timeout=3)
        if streaming:
            try:d.streamoff()
            except Exception:pass
        if connected:
            try:d.end()
            except Exception:pass
        fh.close()
        print('CSV',out/'observations.csv',flush=True)
        print('FLIGHT COMPLETE; DATA LOG ONLY. NO POSITION/HOVER VALIDATION.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    g=parser.add_mutually_exclusive_group(required=True)
    g.add_argument('--self-test',action='store_true')
    g.add_argument('--fly',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test()
    else:run()

if __name__=='__main__':main()
