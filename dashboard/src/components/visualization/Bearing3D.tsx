"use client";

import React, { useEffect, useRef, useState } from "react";
import * as THREE from "three";

interface Bearing3DProps {
  className?: string;
  height?: number | string;
  speed?: number;
}

export default function Bearing3D({
  className = "",
  height = 280,
  speed = 0.003,
}: Bearing3DProps) {
  const mountRef = useRef<HTMLDivElement>(null);
  const [hasWebGL, setHasWebGL] = useState(true);

  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    // Check prefers-reduced-motion
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    // Scene Setup
    const scene = new THREE.Scene();

    // Camera
    const width = container.clientWidth || 340;
    const hNum = typeof height === "number" ? height : 280;
    const camera = new THREE.PerspectiveCamera(38, width / hNum, 0.1, 1000);
    camera.position.set(0, 2.8, 6.2);
    camera.lookAt(0, 0, 0);

    // Renderer
    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "low-power" });
      renderer.setSize(width, hNum);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
      renderer.shadowMap.enabled = false;
      container.appendChild(renderer.domElement);
    } catch (e) {
      setHasWebGL(false);
      return;
    }

    // Engineering Materials (Metallic silver, dark steel, chrome balls)
    const steelMaterial = new THREE.MeshStandardMaterial({
      color: 0xdde3ea,
      metalness: 0.88,
      roughness: 0.22,
    });

    const innerRaceMaterial = new THREE.MeshStandardMaterial({
      color: 0x94a3b8,
      metalness: 0.92,
      roughness: 0.18,
    });

    const ballMaterial = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      metalness: 0.95,
      roughness: 0.12,
    });

    const cageMaterial = new THREE.MeshStandardMaterial({
      color: 0xc4b5fd, // Subdued steel bronze/brass cage tint
      metalness: 0.65,
      roughness: 0.35,
    });

    // Bearing Assembly Group
    const bearingGroup = new THREE.Group();
    scene.add(bearingGroup);

    // 1. Outer Ring (Torus / Cylinder Ring)
    const outerRingGeo = new THREE.TorusGeometry(2.0, 0.32, 24, 64);
    const outerRing = new THREE.Mesh(outerRingGeo, steelMaterial);
    outerRing.rotation.x = Math.PI / 2;
    bearingGroup.add(outerRing);

    // 2. Inner Ring
    const innerRingGeo = new THREE.TorusGeometry(1.15, 0.26, 24, 64);
    const innerRing = new THREE.Mesh(innerRingGeo, innerRaceMaterial);
    innerRing.rotation.x = Math.PI / 2;
    bearingGroup.add(innerRing);

    // 3. Central Shaft Core
    const shaftGeo = new THREE.CylinderGeometry(0.75, 0.75, 0.7, 32);
    const shaftMat = new THREE.MeshStandardMaterial({ color: 0x64748b, metalness: 0.8, roughness: 0.3 });
    const shaft = new THREE.Mesh(shaftGeo, shaftMat);
    bearingGroup.add(shaft);

    // 4. Rolling Balls & Retainer Cage
    const ballCount = 10;
    const trackRadius = 1.58;
    const ballGeo = new THREE.SphereGeometry(0.24, 20, 20);

    const ballsGroup = new THREE.Group();
    for (let i = 0; i < ballCount; i++) {
      const angle = (i / ballCount) * Math.PI * 2;
      const x = Math.cos(angle) * trackRadius;
      const z = Math.sin(angle) * trackRadius;

      const ball = new THREE.Mesh(ballGeo, ballMaterial);
      ball.position.set(x, 0, z);
      ballsGroup.add(ball);
    }
    bearingGroup.add(ballsGroup);

    // 5. Retainer Cage Ring
    const cageGeo = new THREE.TorusGeometry(trackRadius, 0.08, 12, 48);
    const cage = new THREE.Mesh(cageGeo, cageMaterial);
    cage.rotation.x = Math.PI / 2;
    bearingGroup.add(cage);

    // Subtle initial angle tilt for engineering isometric view
    bearingGroup.rotation.x = 0.55;
    bearingGroup.rotation.y = 0.35;

    // Lighting (Studio soft lighting)
    const ambientLight = new THREE.AmbientLight(0xffffff, 1.4);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 2.0);
    dirLight1.position.set(5, 8, 5);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x93c5fd, 1.2); // Cool blue rim fill
    dirLight2.position.set(-5, -3, -4);
    scene.add(dirLight2);

    // Subtle Pointer Interaction
    let targetRotY = 0.35;
    let targetRotX = 0.55;

    const handlePointerMove = (e: MouseEvent) => {
      const rect = container.getBoundingClientRect();
      const x = (e.clientX - rect.left) / rect.width - 0.5;
      const y = (e.clientY - rect.top) / rect.height - 0.5;
      targetRotY = 0.35 + x * 0.4;
      targetRotX = 0.55 + y * 0.3;
    };

    container.addEventListener("mousemove", handlePointerMove);

    // Resize Handler
    const handleResize = () => {
      if (!container || !renderer) return;
      const newW = container.clientWidth || 340;
      const newH = typeof height === "number" ? height : 280;
      camera.aspect = newW / newH;
      camera.updateProjectionMatrix();
      renderer.setSize(newW, newH);
    };

    window.addEventListener("resize", handleResize);

    // Animation Loop
    let animationFrameId: number;

    const animate = () => {
      if (!prefersReducedMotion) {
        bearingGroup.rotation.z += speed;
        ballsGroup.rotation.y += speed * 1.5; // Rolling effect
      }

      // Soft damping towards pointer orientation
      bearingGroup.rotation.y += (targetRotY - bearingGroup.rotation.y) * 0.04;
      bearingGroup.rotation.x += (targetRotX - bearingGroup.rotation.x) * 0.04;

      renderer.render(scene, camera);
      animationFrameId = requestAnimationFrame(animate);
    };

    animate();

    // Cleanup on Unmount
    return () => {
      cancelAnimationFrame(animationFrameId);
      window.removeEventListener("resize", handleResize);
      container.removeEventListener("mousemove", handlePointerMove);

      if (renderer.domElement && renderer.domElement.parentNode) {
        renderer.domElement.parentNode.removeChild(renderer.domElement);
      }

      // Dispose Geometries and Materials
      outerRingGeo.dispose();
      innerRingGeo.dispose();
      shaftGeo.dispose();
      ballGeo.dispose();
      cageGeo.dispose();
      steelMaterial.dispose();
      innerRaceMaterial.dispose();
      ballMaterial.dispose();
      cageMaterial.dispose();
      shaftMat.dispose();
      renderer.dispose();
    };
  }, [height, speed]);

  if (!hasWebGL) {
    return (
      <div className={`flex items-center justify-center p-6 bg-slate-50 border border-slate-200 rounded ${className}`}>
        <svg width="120" height="120" viewBox="0 0 48 48" fill="none" className="text-slate-400">
          <circle cx="24" cy="24" r="22" stroke="#94a3b8" strokeWidth="2" />
          <circle cx="24" cy="24" r="10" stroke="#94a3b8" strokeWidth="2" />
          <circle cx="24" cy="10" r="2.5" fill="#2563eb" />
          <circle cx="38" cy="24" r="2.5" fill="#2563eb" />
          <circle cx="24" cy="38" r="2.5" fill="#2563eb" />
          <circle cx="10" cy="24" r="2.5" fill="#2563eb" />
        </svg>
      </div>
    );
  }

  return (
    <div
      ref={mountRef}
      className={`relative w-full overflow-hidden flex items-center justify-center cursor-grab active:cursor-grabbing ${className}`}
      style={{ height: typeof height === "number" ? `${height}px` : height }}
    />
  );
}
