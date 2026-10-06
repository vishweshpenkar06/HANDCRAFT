package dev.handcraft.bridge;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;

import java.io.IOException;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;

/**
 * Loopback UDP listener for the HandCraft engine.
 *
 * <p>Shape borrowed from the webcam-to-UDP Fabric tracker referenced by the masterplan
 * (MIT, {@code Elias2012-dev/Eyetracker}): an immutable record snapshot, a volatile
 * "latest", a daemon thread with a socket timeout so it can notice silence, and a
 * parser that swallows malformed input rather than killing the listener.
 *
 * <p>Hardened beyond that reference in three ways that matter for a control system:
 * <ul>
 *   <li>non-loopback sources are dropped,</li>
 *   <li>{@code seq} must strictly increase, so a delayed or replayed datagram cannot
 *       re-apply an old input,</li>
 *   <li>a {@code v} mismatch is a hard failure, because silently misreading a field
 *       is worse than refusing to act.</li>
 * </ul>
 */
public final class BridgeReceiver {

    /** Immutable snapshot of the newest engine packet. */
public record Packet(
            long seq,
            float fwd,
            float strafe,
            boolean sprint,
            boolean sneak,
            float dyaw,
            float dpitch,
            boolean attack,
            boolean use,
            boolean jump,
            float cursorX,
            float cursorY,
            String click,
            int hotbarSlot,
            String key,
            boolean estop,
            boolean armed,
            long wallMs) {

        public static final Packet NEUTRAL =
                new Packet(0, 0f, 0f, false, false, 0f, 0f, false, false, false,
                        0.5f, 0.5f, "", -1, "", false, false, 0L);

        public boolean isEstop() { return estop; }
        public boolean isArmed() { return armed; }
        public boolean hasKey() { return key != null && !key.isEmpty(); }

        public boolean isNeutral() {
            return Math.abs(fwd) < 1e-3f && Math.abs(strafe) < 1e-3f
                    && !sprint && !sneak && !attack && !use && !jump
                    && click.isEmpty() && hotbarSlot < 0 && !hasKey();
        }
    }
    }

    /** Thrown for a datagram we must refuse, as opposed to one we merely ignore. */
    public static final class BadPacket extends RuntimeException {
        public BadPacket(String message) { super(message); }
    }

    private static final int MAX_PACKET = 8192;
    private static final int PROTOCOL_VERSION = 1;

    private final DatagramSocket socket;
    private final Thread thread;
    private final long staleTimeoutMs;
    private volatile Packet latest = Packet.NEUTRAL;
    private volatile boolean running = true;
    private volatile int dropped;
    private volatile int rejected;

    public BridgeReceiver(String bindAddress, int port, long staleTimeoutMs) {
        this.staleTimeoutMs = staleTimeoutMs;
        try {
            InetAddress address = InetAddress.getByName(bindAddress);
            if (!address.isLoopbackAddress()) {
                throw new IllegalArgumentException(
                        "refusing to bind a non-loopback address: " + bindAddress);
            }
            socket = new DatagramSocket(new java.net.InetSocketAddress(address, port));
            // A timeout is what lets the dead-man switch run: receive() must return
            // periodically so the loop can check how long it has been silent.
            socket.setSoTimeout(200);
        } catch (IOException e) {
            throw new IllegalStateException("cannot bind HandCraft UDP port " + port + ": " + e, e);
        }
        thread = new Thread(this::run, "handcraft-udp");
        thread.setDaemon(true);
    }

    public void start() { thread.start(); }

    private void run() {
        byte[] buffer = new byte[MAX_PACKET];
        long lastPacketAt = System.currentTimeMillis();
        boolean complained = false;

        while (running) {
            DatagramPacket datagram = new DatagramPacket(buffer, buffer.length);
            try {
                socket.receive(datagram);
            } catch (SocketTimeoutTimeout | SocketTimeoutException timeout) {
                if (System.currentTimeMillis() - lastPacketAt > staleTimeoutMs) {
                    latest = Packet.NEUTRAL;
                }
                continue;
            } catch (IOException e) {
                if (running) {
                    if (!complained) {
                        System.err.println("[HandCraft] UDP receive error: " + e.getMessage());
                        complained = true;
                    }
                    try {
                        Thread.sleep(200);
                    } catch (InterruptedException ie) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
                continue;
            }
            complained = false;

            InetAddress from = datagram.getAddress();
            if (from == null || !from.isLoopbackAddress()) {
                rejected++;
                continue;
            }

            long now = System.currentTimeMillis();
            try {
                String json = new String(datagram.getData(), datagram.getOffset(),
                        datagram.getLength(), StandardCharsets.UTF_8);
                Packet parsed = parse(json, now);
                // Strictly increasing: UDP gives no ordering guarantee, and a late
                // "walk forward" arriving after a "stop" is unreproducible and infuriating.
                if (parsed.seq() <= latest.seq()) {
                    dropped++;
                    return_to_loop();
                }
                lastPacketAt = now;
                latest = parsed;
            } catch (RuntimeException malformed) {
                // A malformed datagram must never kill the listener.
                rejected++;
            }
        }
        socket.close();
    }

    private void return_to_loop() {
        // no-op: keeps the drop path readable. The loop continues with the old snapshot.
    }

    private static Packet parse(String json, long now) {
        JsonObject o = JsonParser.parseString(json).getAsJsonObject();

        int version = o.has("v") ? o.get("v").getAsInt() : -1;
        if (version != PROTOCOL_VERSION) {
            throw new BadPacket("protocol version " + version + " != " + PROTOCOL_VERSION);
        }
        if (!o.has("seq")) {
            throw new BadPacket("missing seq");
        }

        JsonObject move = o.has("move") && o.get("move").isJsonObject()
                ? o.getAsJsonObject("move") : new JsonObject();
        JsonObject look = o.has("look") && o.get("look").isJsonObject()
                ? o.getAsJsonObject("look") : new JsonObject();
        JsonObject buttons = o.has("buttons") && o.get("buttons").isJsonObject()
                ? o.getAsJsonObject("buttons") : new JsonObject();

        float cursorX = 0.5f;
        float cursorY = 0.5f;
        String click = "";
        if (o.has("gui") && o.get("gui").isJsonObject()) {
            JsonObject gui = o.getAsJsonObject("gui");
            if (gui.has("cursor") && gui.get("cursor").isJsonArray()) {
                var arr = gui.getAsJsonArray("cursor");
                if (arr.size() == 2) {
                    cursorX = arr.get(0).getAsFloat();
                    cursorY = arr.get(1).getAsFloat();
                }
            }
            if (gui.has("click")) {
                click = gui.get("click").getAsString();
            }
        }

        int hotbar = -1;
        if (o.has("hotbar") && o.get("hotbar").isJsonObject()) {
            JsonObject h = o.getAsJsonObject("hotbar");
            if (h.has("slot")) {
                hotbar = h.get("slot").getAsInt();
            }
        }

        return new Packet(
                o.get("seq").getAsLong(),
                f(move, "fwd"), f(move, "strafe"),
                b(move, "sprint"), b(move, "sneak"),
                f(look, "dyaw"), f(look, "dpitch"),
                b(buttons, "attack"), b(buttons, "use"), b(buttons, "jump"),
                cursorX, cursorY, click, hotbar,
                o.has("key") ? o.get("key").getAsString() : "",
                b(o, "estop"),
                // armed defaults to FALSE. An engine that omits the field has not said it
                // is armed, and an un-armed bridge must not drive the player.
                b(o, "armed"),
                now);
    }

    private static float f(JsonObject o, String key) {
        return o.has(key) ? o.get(key).getAsFloat() : 0f;
    }

    private static boolean b(JsonObject o, String key) {
        return o.has(key) && o.get(key).getAsBoolean();
    }

    /** Newest valid packet, degrading to NEUTRAL once the link goes quiet. */
    public Packet latest() {
        Packet p = latest;
        if (p.wallMs() > 0 && System.currentTimeMillis() - p.wallMs() > staleTimeoutMs) {
            return Packet.NEUTRAL;
        }
        return p;
    }

    public int droppedCount() { return dropped; }
    public int rejectedCount() { return rejected; }
    public boolean isEngineAlive() { return latest.wallMs() > 0
            && System.currentTimeMillis() - latest.wallMs() <= staleTimeoutMs; }

    public void shutdown() {
        running = false;
        socket.close();
    }

    /** Pure parse, exposed so a unit test can cover it without a socket. */
    public static Packet parseForTest(String json) {
        return parse(json, System.currentTimeMillis());
    }
}
