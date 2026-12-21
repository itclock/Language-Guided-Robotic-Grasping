using UnityEngine;

namespace VLA.RobotPlatform.Controllers
{
    // A matching MonoScript file lets the real scene serialize unowned
    // callback receivers before the articulation actors enter Play. Ownership
    // is still assigned by the fresh contact session, never by scene data.
    public sealed class WsgNativeContactRecorder:MonoBehaviour
    {
        internal WsgNativeContactDiscovery owner;
        void OnCollisionEnter(Collision collision){owner?.Record(gameObject,collision);}
        void OnCollisionStay(Collision collision){owner?.Record(gameObject,collision);}
    }
}
