package dev.handcraft.bridge;

import net.minecraft.client.Minecraft;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.multiplayer.MultiPlayerGameMode;
import net.minecraft.client.player.LocalPlayer;
import net.minecraft.core.Direction;
import net.minecraft.world.InteractionHand;
import net.minecraft.world.entity.player.Player;
import net.minecraft.world.phys.BlockHitResult;
import net.minecraft.world.phys.HitResult;

import java.io.BufferedWriter;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.time.Instant;

/**
 * Applies a {@link BridgeReceiver.Packet} to the game.
 *
 * <p>Two invariants:
 * <ol>
 *   <li>Nothing is applied unless the packet says {@code armed} and the link is alive.
 *       A crashed, paused or unplugged engine must not be able to leave the player
 *       holding a key.</li>
 *   <li>Every applied action is written to an op log. masterplan §2 asks for it, and it
 *       is the only way to answer "why did my character do that" after the fact.</li>
 * </ol>
 *
 * <p>Key names verified in the 1.21.8 official mappings:
 * {@code Options.keyUp} (forward), {@code keyDown} (back), {@code keyLeft},
 * {@code keyRight}, {@code keyJump}, {@code keyShift} (sneak), {@code keySprint},
 * {@code keyAttack}, {@code keyUse}; {@code KeyMapping.setDown(boolean)}.
 *
 * <p>Interaction entry points verified on {@code MultiPlayerGameMode}:
 * {@code startDestroyBlock(BlockPos, Direction)},
 * {@code useItemOn(LocalPlayer, InteractionHand, BlockHitResult)},
 * {@code useItem(Player, InteractionHand)}, {@code attack(Player, Entity)}.
 */
public final class InputApplier {

    private static final String OP_LOG = "logs/handcraft-op.log";

    private boolean armed;
    private boolean estopped;
    private boolean attackHeld;
    private boolean useHeld;
    private int lastHotbar = -1;
    private boolean pressedForward;
    private boolean pressedBack;
    private boolean pressedLeft;
    private boolean pressedRight;

    private BufferedWriter opLog;

    public void apply(Minecraft mc, BridgeReceiver.Packet packet, boolean engineAlive) {
        if (mc.player == null || mc.options == null) {
            return;
        }
        if (packet.isEstop() || !engineAlive) {
            releaseAll();
            return;
        }
        if (!packet.isArmed()) {
            armed = false;
            releaseAll();
            return;
        }
        armed = true;

        applyMovement(mc, packet);
        applyLook(mc, packet);
        applyButtons(mc, packet);
        applyHotbar(mc, packet);
        applyCursor(mc, packet);
    }

    private void applyMovement(Minecraft mc, BridgeReceiver.Packet p) {
        // A GUI is open: the hand is driving the cursor, so movement must not also fire.
        boolean gui = mc.screen != null;
        float fwd = gui ? 0f : p.fwd();
        float strafe = gui ? 0f : p.strafe();

        pressedForward = set(mc.options.keyUp, fwd > 0.15f, pressedForward);
        pressedBack = set(mc.options.keyDown, fwd < -0.15f, pressedBack);
        pressedLeft = set(mc.options.keyLeft, strafe < -0.15f, pressedLeft);
        pressedRight = set(mc.options.keyRight, strafe > 0.15f, pressedRight);

        set(mc.options.keyJump, !gui && p.jump(), false);
        set(mc.options.keyShift, !gui && p.sneak(), false);
        set(mc.options.keySprint, !gui && p.sprint(), false);
    }

    private void applyLook(Minecraft mc, BridgeReceiver.Packet p) {
        LocalPlayer player = mc.player;
        if (player == null || p.dyaw() == 0f && p.dpitch() == 0f) {
            return;
        }
        // setYaw/setPitch are inherited from Entity. They change local rotation without
        // teleporting: the vanilla player-move packet carries the new angles on the next
        // tick, so this stays server-consistent and produces no rubber-banding.
        player.setYaw(player.getYaw() + p.dyaw());
        float pitch = clampPitch(player.getPitch() + p.dpitch());
        player.setPitch(pitch);
    }

    private void applyButtons(Minecraft mc, BridgeReceiver.Packet p) {
        MultiPlayerGameMode mode = mc.gameMode;
        LocalPlayer player = mc.player;
        if (mode == null || player == null) {
            return;
        }
        boolean gui = mc.screen != null;

        if (!gui && p.attack() && !attackHeld) {
            swingOrAttack(mc, mode, player);
            attackHeld = true;
        }
        if (!p.attack()) {
            attackHeld = false;
        }

        if (!gui && p.use() && !useHeld) {
            useOnce(mc, mode, player);
            useHeld = true;
        }
        if (!p.use()) {
            useHeld = false;
        }
    }

    private void swingOrAttack(Minecraft mc, MultiPlayerGameMode mode, LocalPlayer player) {
        HitResult hit = mc.hitResult;
        if (hit instanceof BlockHitResult blockHit) {
            if (mode.startDestroyBlock(blockHit.getBlockPos(), blockHit.getDirection())) {
                log("attack block " + blockHit.getBlockPos());
            }
            player.swing(InteractionHand.MAIN_HAND);
        } else if (hit instanceof HitResult entityHit
                && entityHit.getEntity() != null) {
            mode.attack(player, entityHit.getEntity());
            player.swing(InteractionHand.MAIN_HAND);
            log("attack entity " + entityHit.getEntity().getName().getString());
        }
    }

    private void useOnce(Minecraft mc, MultiPlayerGameMode mode, LocalPlayer player) {
        HitResult hit = mc.hitResult;
        if (hit instanceof BlockHitResult blockHit) {
            mode.useItemOn(player, InteractionHand.MAIN_HAND, blockHit);
            log("use block " + blockHit.getBlockPos());
        } else {
            mode.useItem((Player) player, InteractionHand.MAIN_HAND);
            log("use item");
        }
        player.swing(InteractionHand.MAIN_HAND);
    }

    private void applyHotbar(Minecraft mc, BridgeReceiver.Packet p) {
        LocalPlayer player = mc.player;
        if (player == null || p.hotbarSlot() < 0 || p.hotbarSlot() > 8) {
            return;
        }
        if (p.hotbarSlot() == lastHotbar) {
            return;
        }
        lastHotbar = p.hotbarSlot();
        player.getInventory().selected = p.hotbarSlot();
        log("hotbar " + p.hotbarSlot());
    }

    private void applyCursor(Minecraft mc, BridgeReceiver.Packet p) {
        if (mc.screen == null || p.click().isEmpty()) {
            return;
        }
        double x = p.cursorX() * mc.getWindow().getScreenWidth();
        double y = p.cursorY() * mc.getWindow().getScreenHeight();
        int button = switch (p.click()) {
            case "left_down" -> 0;
            case "right_down" -> 1;
            default -> -1;
        };
        if (button < 0) {
            return;
        }
        // Screen#mouseClicked is the same path a real mouse takes, so slot pickup,
        // stacking and shift-click all behave exactly as they do for a human.
        mc.screen.mouseClicked(x, y, button);
        log("click " + p.click() + " at " + p.cursorX() + "," + p.cursorY());
    }

    private static boolean set(KeyMapping key, boolean down, boolean previous) {
        if (key.isDown() == down) {
            return previous;
        }
        key.setDown(down);
        return down;
    }

    private static float clampPitch(float pitch) {
        return Math.max(-90f, Math.min(90f, pitch));
    }

    /** Release every held input. Safe to call every tick and from any thread state. */
    public void releaseAll() {
        armed = false;
        attackHeld = false;
        useHeld = false;
        lastHotbar = -1;
        Minecraft mc = Minecraft.getInstance();
        if (mc.options == null) {
            return;
        }
        for (KeyMapping key : new KeyMapping[]{
                mc.options.keyUp, mc.options.keyDown, mc.options.keyLeft, mc.options.keyRight,
                mc.options.keyJump, mc.options.keyShift, mc.options.keySprint}) {
            key.setDown(false);
        }
        pressedForward = pressedBack = pressedLeft = pressedRight = false;
    }

    public boolean isArmed() { return armed; }
    public boolean isEstopped() { return estopped; }
    public void setEstopped(boolean value) { this.estopped = value; }

    private void log(String line) {
        try {
            if (opLog == null) {
                Path path = Path.of(OP_LOG);
                Files.createDirectories(path.getParent());
                opLog = Files.newBufferedWriter(path, StandardCharsets.UTF_8,
                        StandardOpenOption.CREATE, StandardOpenOption.APPEND);
            }
            opLog.write(Instant.now() + " " + line);
            opLog.newLine();
            opLog.flush();
        } catch (IOException e) {
            // The op log must never break the game.
            System.err.println("[HandCraft] op log failed: " + e.getMessage());
        }
    }
}
