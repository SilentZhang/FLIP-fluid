package com.appdev.flipfluid;

import android.content.Context;
import android.opengl.GLSurfaceView;

public class FluidSurfaceView extends GLSurfaceView {

    public FluidSurfaceView(Context context, FluidRenderer renderer) {
        super(context);
        setEGLContextClientVersion(2);
        setRenderer(renderer);
        setRenderMode(GLSurfaceView.RENDERMODE_CONTINUOUSLY);
    }
}
