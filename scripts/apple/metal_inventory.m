#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

static const char * family_name(NSInteger family) {
    switch (family) {
        case 1001: return "Apple1";
        case 1002: return "Apple2";
        case 1003: return "Apple3";
        case 1004: return "Apple4";
        case 1005: return "Apple5";
        case 1006: return "Apple6";
        case 1007: return "Apple7";
        case 1008: return "Apple8";
        case 1009: return "Apple9";
        case 1010: return "Apple10";
        case 1011: return "Apple11";
        case 2001: return "Mac1";
        case 2002: return "Mac2";
        case 3001: return "Common1";
        case 3002: return "Common2";
        case 3003: return "Common3";
        case 4001: return "iOSMac1";
        case 4002: return "iOSMac2";
        case 5001: return "Metal3";
        case 5002: return "Metal4";
        default:   return "Unknown";
    }
}

static void endline(void) {
    putchar(10);
}

int main(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            printf("metal.device.present=false"); endline();
            return 2;
        }

        printf("metal.device.present=true"); endline();
        printf("device.name=%s", [[device name] UTF8String]); endline();
        printf("device.hasUnifiedMemory=%s", device.hasUnifiedMemory ? "true" : "false"); endline();
        printf("device.maxThreadgroupMemoryLength=%lu", (unsigned long) device.maxThreadgroupMemoryLength); endline();
        printf("device.maxBufferLength=%lu", (unsigned long) device.maxBufferLength); endline();
        printf("device.recommendedMaxWorkingSetSize=%lu", (unsigned long) device.recommendedMaxWorkingSetSize); endline();
        printf("device.currentAllocatedSize=%lu", (unsigned long) device.currentAllocatedSize); endline();

        const NSInteger families[] = {
            1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011,
            2001, 2002,
            3001, 3002, 3003,
            4001, 4002,
            5001, 5002,
        };
        for (size_t i = 0; i < sizeof(families)/sizeof(families[0]); ++i) {
            const NSInteger family = families[i];
            printf("family.%s(%ld)=%s", family_name(family), (long) family,
                   [device supportsFamily:(MTLGPUFamily) family] ? "true" : "false");
            endline();
        }
    }
    return 0;
}
