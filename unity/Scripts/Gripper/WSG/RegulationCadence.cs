using System;

namespace WsgControlScheduling
{
    // Counts real FixedUpdate callbacks; never calls Physics.Simulate and never
    // manufactures missed control work from a wall-clock jump. Default20ms
    // projects retain one regulation call per physics step;5ms uses one in4.
    public sealed class RegulationCadence
    {
        public int PhysicsTicks {get;private set;}
        public int ControlTicks {get;private set;}
        public bool Failed {get;private set;}
        float configuredStep;
        int stride;
        public bool Due(float step)
        {
            if(Failed)throw new InvalidOperationException("CONTROL_CADENCE_STICKY_FAULT");
            if(step!=.005f&&step!=.02f){Failed=true;throw new InvalidOperationException("CONTROL_CADENCE_STEP_UNSUPPORTED");}
            if(stride==0){configuredStep=step;stride=step==.005f?4:1;}
            if(step!=configuredStep){Failed=true;throw new InvalidOperationException("CONTROL_CADENCE_CHANGED_DURING_SESSION");}
            PhysicsTicks++;
            if(PhysicsTicks%stride!=0)return false;
            ControlTicks++;return true;
        }
    }
}
