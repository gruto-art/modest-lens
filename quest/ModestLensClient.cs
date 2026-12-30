// ModestLens for Meta Quest 3 / 3S. NOT YET TESTED ON A HEADSET.
// Add to a scene of github.com/oculus-samples/Unity-PassthroughCameraApiSamples (Oculus SDK licence):
// put it on an empty GameObject, assign the PassthroughCameraAccess component and a Quad whose material uses ModestLens/Overlay.
using System; using System.IO; using System.Net.Sockets; using System.Threading; using Meta.XR; using UnityEngine;

public class ModestLensClient : MonoBehaviour
{
    [SerializeField] PassthroughCameraAccess cam;
    [SerializeField] Renderer quad;                 // built-in Quad mesh
    [SerializeField] float distance = 2f;           // metres; people nearer or farther show slight parallax
    [SerializeField] string host = "127.0.0.1";     // adb reverse tcp:8799 tcp:8799
    [SerializeField] int port = 8799;

    Texture2D shot, color, alpha; RenderTexture rt; Thread net; volatile bool run = true;
    readonly object gate = new(); byte[] outJpg, inColor, inAlpha; bool busy, ready;
    Pose shotPose; Vector3 center; Vector2 size;

    void Start()
    {
        color = new Texture2D(2, 2); alpha = new Texture2D(2, 2); quad.enabled = false;
        quad.material.SetTexture("_MainTex", color); quad.material.SetTexture("_Alpha", alpha);
        net = new Thread(Loop) { IsBackground = true }; net.Start();
    }

    void Update()
    {
        if (!cam.IsPlaying) return;
        lock (gate)
        {
            if (ready)
            {
                ready = false; busy = false; quad.enabled = inColor != null;
                if (inColor != null)
                {
                    color.LoadImage(inColor); alpha.LoadImage(inAlpha);
                    // drawn where the camera was when the frame was taken, so head motion during processing does not shift it
                    quad.transform.SetPositionAndRotation(center, shotPose.rotation); quad.transform.localScale = new Vector3(size.x, size.y, 1);
                }
            }
            if (busy) return;
            busy = true;
        }
        var src = cam.GetTexture(); int w = 1280, h = Mathf.RoundToInt(1280f * src.height / src.width);
        if (rt == null) { rt = new RenderTexture(w, h, 0); shot = new Texture2D(w, h, TextureFormat.RGB24, false); }
        shotPose = cam.GetCameraPose(); Place();
        Graphics.Blit(src, rt); var old = RenderTexture.active; RenderTexture.active = rt;
        shot.ReadPixels(new Rect(0, 0, w, h), 0, 0); RenderTexture.active = old;
        var jpg = shot.EncodeToJPG(80); lock (gate) { outJpg = jpg; Monitor.Pulse(gate); }
    }

    // image rectangle on a plane in front of the camera, same maths as Meta's CameraToWorld sample
    void Place()
    {
        var n = shotPose.rotation * Vector3.forward; var plane = new Plane(-n, shotPose.position + n * distance);
        Vector3 P(float u, float v) { var r = cam.ViewportPointToRay(new Vector2(u, v)); plane.Raycast(r, out var d); return r.GetPoint(d); }
        Vector3 l = P(0, .5f), r2 = P(1, .5f), b = P(.5f, 0), t = P(.5f, 1);
        size = new Vector2((r2 - l).magnitude, (t - b).magnitude); center = (l + r2 + b + t) * .25f;
    }

    void Loop()
    {
        while (run)
        {
            try
            {
                using var c = new TcpClient(host, port) { NoDelay = true }; using var io = new BinaryReader(c.GetStream()); var o = c.GetStream();
                while (run)
                {
                    byte[] j; lock (gate) { while (outJpg == null && run) Monitor.Wait(gate, 200); j = outJpg; outJpg = null; }
                    if (j == null) break;
                    o.Write(BitConverter.GetBytes(j.Length), 0, 4); o.Write(j, 0, j.Length);
                    byte[] Read() { int k = io.ReadInt32(); return k == 0 ? null : io.ReadBytes(k); }
                    var a = Read(); var m = Read(); lock (gate) { inColor = a; inAlpha = m; ready = true; }
                }
            }
            catch (Exception e) { Debug.LogWarning("ModestLens: " + e.Message); lock (gate) { inColor = null; ready = true; } Thread.Sleep(1000); }
        }
    }
    void OnDestroy() { run = false; }
}
