"""SSL-Vision's frames drawn in a process of their own (sim/vision.py VisionProc): python -m sim.vision_proc FD, from
the sport's directory; FD is the socket of a multiprocessing Connection to the match."""
import sys
from multiprocessing.connection import Connection

from sim import vision

if __name__ == "__main__":
    vision.serve(Connection(int(sys.argv[1])))
