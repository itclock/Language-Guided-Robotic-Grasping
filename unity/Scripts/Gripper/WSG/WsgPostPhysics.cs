using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.LowLevel;

namespace VLA.RobotPlatform.Controllers
{
    // Paired callbacks immediately before/after EACH native physics call,
    // including catch-up steps. Both become active in the same loop revision,
    // unlike adding an after-hook while already-running FixedUpdate begins.
    // No simulation or global time-setting API is used by this adapter.
    public static class WsgPostPhysics
    {
        static readonly List<Action> observers = new List<Action>();
        static readonly Dictionary<Action,Action> beforeByObserver = new Dictionary<Action,Action>();
        struct Marker { }
        struct BeforeMarker { }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        static void ResetForPlay()
        {
            observers.Clear();
            beforeByObserver.Clear();
            var loop = Remove(PlayerLoop.GetCurrentPlayerLoop());
            PlayerLoop.SetPlayerLoop(loop);
        }

        public static void Add(Action observer) { Add(null, observer); }

        public static void Add(Action beforePhysics, Action observer)
        {
            WsgJointPair.Need(observer != null && !observers.Contains(observer), "WSG_POST_PHYSICS_DUPLICATE_OWNER");
            if (observers.Count == 0)
            {
                int found = 0;
                var loop = Install(Remove(PlayerLoop.GetCurrentPlayerLoop()), ref found);
                WsgJointPair.Need(found == 1, "WSG_ONE_NATIVE_PHYSICS_SYSTEM_REQUIRED");
                PlayerLoop.SetPlayerLoop(loop);
            }
            observers.Add(observer);
            if (beforePhysics != null) beforeByObserver.Add(observer, beforePhysics);
        }

        public static void Remove(Action observer)
        {
            observers.Remove(observer);
            beforeByObserver.Remove(observer);
            if (observers.Count == 0)
                PlayerLoop.SetPlayerLoop(Remove(PlayerLoop.GetCurrentPlayerLoop()));
        }

        static PlayerLoopSystem Install(PlayerLoopSystem parent, ref int found)
        {
            if (parent.subSystemList == null) return parent;
            var values = new List<PlayerLoopSystem>();
            foreach (var child in parent.subSystemList)
            {
                if (child.type == typeof(UnityEngine.PlayerLoop.FixedUpdate.PhysicsFixedUpdate))
                {
                    found++;
                    values.Add(new PlayerLoopSystem { type = typeof(BeforeMarker), updateDelegate = DispatchBefore });
                    values.Add(Install(child, ref found));
                    values.Add(new PlayerLoopSystem { type = typeof(Marker), updateDelegate = Dispatch });
                }
                else values.Add(Install(child, ref found));
            }
            parent.subSystemList = values.ToArray(); return parent;
        }

        static PlayerLoopSystem Remove(PlayerLoopSystem parent)
        {
            if (parent.subSystemList == null) return parent;
            var values = new List<PlayerLoopSystem>();
            foreach (var child in parent.subSystemList)
                if (child.type != typeof(Marker) && child.type != typeof(BeforeMarker)) values.Add(Remove(child));
            parent.subSystemList = values.ToArray(); return parent;
        }

        static void Dispatch()
        {
            foreach (var observer in observers.ToArray())
                try { observer(); } catch (Exception error) { Debug.LogException(error); }
        }

        static void DispatchBefore()
        {
            foreach (var observer in new List<Action>(beforeByObserver.Values))
                try { observer(); } catch (Exception error) { Debug.LogException(error); }
        }

        internal static int OwnerCount => observers.Count;
    }
}
