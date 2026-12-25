#!/usr/bin/env python3
"""Guard1 whose level follows the number in the file argv[1] (for tests)."""
import sys
import dbus, dbus.mainloop.glib, dbus.service
from gi.repository import GLib
dbus.mainloop.glib.DBusGMainLoop(set_as_default=True)
bus = dbus.SessionBus()
name = dbus.service.BusName("vn.sparc.esca.Guard1", bus)
class Guard(dbus.service.Object):
    level = 0
    @dbus.service.method("vn.sparc.esca.Guard1", out_signature="uas")
    def GetLevel(self):
        return dbus.UInt32(Guard.level), dbus.Array([], signature="s")
    @dbus.service.signal("vn.sparc.esca.Guard1", signature="uuas")
    def LevelChanged(self, level, previous, reasons):
        pass
g = Guard(bus, "/vn/sparc/esca/Guard1")
def poll():
    try:
        want = int(open(sys.argv[1]).read())
    except (OSError, ValueError):
        return True
    if want != Guard.level:
        prev, Guard.level = Guard.level, want
        g.LevelChanged(dbus.UInt32(want), dbus.UInt32(prev), dbus.Array(["test"], signature="s"))
    return True
GLib.timeout_add(100, poll)
print("ready", flush=True)
GLib.MainLoop().run()
