package dev.handcraft.bridge;

import com.google.gson.JsonObject;
import net.minecraft.client.Minecraft;
import net.minecraft.client.gui.screens.Screen;
import net.minecraft.world.item.ItemStack;

import java.io.IOException;
import java.net.DatagramPacket;
import java.net.DatagramSocket;
import java.net.InetAddress;
import java.net.SocketTimeoutException;
import java.nio.charset.StandardCharsets;

/**
 * Streams game state back to the engine.
 *
 * <p>This is the whole point of Backend B: masterplan Â§9.2's context-aware gestures need
 * to know whether a GUI is open, what is held, and what the crosshair is on. Without the
 * back-channel the Python side has to guess, or require a manual mode toggle.
 *
 * <p>Also the bridge's reachability signal: the engine's {@code probe()} waits for one of
 * these, which is how {@code backend: auto} decides between the mod and OS injection.
 */
public final class StateSender {

    private static final int PROTOCOL_VERSION = 1;
    private static final int RATE_HZ = 20;

    private final DatagramSocket socket;
    private final InetAddress host;
    private final int port;
    private int seq;
    private long lastSendMs;

    public StateSender(String hostName, int port) {
        this.port = port;
        try {
            InetAddress address = InetAddress.getByName(hostName);
            if (!address.isLoopbackAddress()) {
                throw new IllegalArgumentException("refusing to send state to " + hostName);
            }
            this.host = address;
            this.socket = new DatagramSocket();
            socket.connect(address, port);
            socket.setSoTimeout(200);
        } catch (IOException e) {
            throw new IllegalStateException("cannot open HandCraft state socket: " + e, e);
        }
    }

    public void send(Minecraft mc, BridgeReceiver.Packet lastPacket) {
        long now = System.currentTimeMillis();
        if (now - lastSendMs < 1000L / RATE_HZ) {
            return;
        }
        lastSendMs = now;
        try {
            JsonObject o = new JsonObject();
            o.addProperty("v", PROTOCOL_VERSION);
            o.addProperty("t", now / 1000.0);
            o.addProperty("seq", ++seq);

            o.addProperty("gui_open", guiName(mc.screen));
            o.addProperty("held", heldId(mc));

            JsonObject target = new JsonObject();
            if (mc.hitResult != null) {
                target.addProperty("type", mc.hitResult.getType().name().toLowerCase());
                if (mc.hitResult.getType() == net.minecraft.world.phys.HitResult.Type.BLOCK) {
                    var blockHit = (net.minecraft.world.phys.BlockHitResult) mc.hitResult;
                    var pos = blockHit.getBlockPos();
                    JsonObject p = new JsonObject();
                    p.addProperty("x", pos.getX());
                    p.addProperty("y", pos.getY());
                    p.addProperty("z", pos.getZ());
                    target.add("pos", p);
                    target.addProperty("id", blockHit.getBlockState().getBlock()
                            .builtInRegistryHolder().key.location().toString());
                } else {
                    target.add("pos", new JsonObject());
                }
            }
            o.add("target", target);

            o.addProperty("health", mc.player == null ? 20f : mc.player.getHealth());
            o.addProperty("in_water", mc.player != null && mc.player.isInWater());
            o.addProperty("on_ground", mc.player != null && mc.player.onGround());
            o.addProperty("yaw", mc.player == null ? 0f : mc.player.getYaw());
            o.addProperty("pitch", mc.player == null ? 0f : mc.player.getPitch());

            byte[] data = o.toString().getBytes(StandardCharsets.UTF_8);
            socket.send(new DatagramPacket(data, data.length));
        } catch (IOException e) {
            // Telemetry must never kill the tick loop.
        }
    }

    private static String guiName(Screen screen) {
        if (screen == null) {
            return "closed";
        }
        String cls = screen.getClass().getSimpleName();
        return switch (cls) {
            case "InventoryScreen", "CreativeModeInventoryScreen" -> "inventory";
            case "ChestMenu", "GenericContainerScreen", "LargeChestScreen" -> "chest";
            case "CraftingScreen", "CraftingMenuScreen" -> "crafting";
            case "ChatScreen", "ChatInputScreen" -> "chat";
            case "PauseScreen", "OptionsScreen" -> "paused";
            default -> "unknown";
        };
    }

    private static String heldId(Minecraft mc) {
        if (mc.player == null) {
            return "";
        }
        ItemStack stack = mc.player.getMainHandItem();
        if (stack == null || stack.isEmpty()) {
            return "";
        }
        return stack.getItem().builtInRegistryHolder().key.location().toString();
    }

    public void close() {
        socket.close();
    }
}
